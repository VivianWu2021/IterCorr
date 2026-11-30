"""
Ablation (C4): KS single-resolution training, sd mode.

No coarse-to-fine curriculum: every time window trains directly on the fine
grid (nt x nx_fine = 51 x 256) with a freshly initialised model, and u1 starts
as the tiled initial condition (no coarse stage, no warm-start, no spectral
upsampling). Everything else (sigma schedule, K, ScalePINN, optimiser, IC
advancement to the next window) is the fine stage of the curriculum run: the
script calls `_run_sigma_loop` from the backbone's trainer.

UNet: the loop is called with `is_fine=False`. The forward pass is the same
for both values (pad nt -> UNet -> unpad, directly on the 256 grid); the flag
only selects the loss functions: is_fine=False uses the coarse-stage losses
(loss_u weight 1e-2; the fine-stage losses use weight 0).

The trajectory error is the relative L2 over all windows concatenated (same
formula as ks/train_{fno,unet,cvit,mlp}.py) and is printed next to the curriculum result for
the same seed, if that file exists.

Run:
    python ks/train_single_res.py --model fno --gpu 0
    python ks/train_single_res.py --model unet --gpu 1 --seed 3999
"""

import os, sys, time, argparse, importlib
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, _ROOT)

# ------------------------------------------------------------------ #
#  Settings — edit here                                               #
# ------------------------------------------------------------------ #
DEFAULT_SEED   = {'fno': 9999, 'unet': 3999, 'cvit': 90, 'mlp': 43}  # curriculum results exist for these
mode           = 'sd'
save_dir       = os.path.join(_ROOT, 'results', 'ks_single_res')
curriculum_dir = os.path.join(_ROOT, 'results', 'ks_all')
# ------------------------------------------------------------------ #

_parser = argparse.ArgumentParser()
_parser.add_argument('--model', required=True, choices=['fno', 'unet', 'cvit', 'mlp'])
_parser.add_argument('--gpu', default='0')
_parser.add_argument('--seed', type=int, default=None)
_parser.add_argument('--save_dir', default=save_dir)
_args = _parser.parse_args()
model_name = _args.model
seed = _args.seed if _args.seed is not None else DEFAULT_SEED[model_name]
save_dir = _args.save_dir

os.environ['CUDA_DEVICE_ORDER']             = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES']          = _args.gpu
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

import numpy as np
import jax
jax.config.update('jax_enable_x64', True)   # same as the ks/train_<model>.py scripts
import jax.numpy as jnp
from jax import random

from src import FNO2d, FourierUNet, CVit, CVitAdapter, FourierMlp, MlpAdapter
from src import exp_sigma_schedule, create_train_state
from ks import pde

os.makedirs(save_dir, exist_ok=True)


class _NoRun:
    """Stand-in for a wandb run (the trainers' loop only calls .log)."""
    def log(self, *args, **kwargs):
        pass


def trajectory_error(u_total_f, u_gt_total_f):
    """Relative L2 over the whole trajectory (all windows concatenated).
    The last frame of each window except the final one is dropped: it is the
    same time as the next window's first frame."""
    u = np.concatenate([np.asarray(x)[:-1] for x in u_total_f[:-1]] + [np.asarray(u_total_f[-1])], axis=0)
    g = np.concatenate([np.asarray(x)[:-1] for x in u_gt_total_f[:-1]] + [np.asarray(u_gt_total_f[-1])], axis=0)
    return float(np.linalg.norm(u - g) / np.linalg.norm(g))


def build_fine(model_name, config, data, sigmas):
    """Return (init_module, init_shape, run_loop) for the fine grid.
    run_loop(state, u1, u_gt, u_ic, key, run, step_offset, tag) calls the
    backbone trainer's _run_sigma_loop with its own argument order."""
    if model_name == 'fno':
        from ks.trainer_fno import _run_sigma_loop
        model = FNO2d(**config.model)

        def run_loop(state, u1, u_gt, u_ic, key, run, step_offset, tag):
            return _run_sigma_loop(config, state, model, u1,
                                   data['grf_fine'], data['grids_fine'], u_gt, u_ic,
                                   sigmas, key, run, step_offset, tag, mode)
        return model, config.x_dim_fine, run_loop

    if model_name == 'unet':
        from ks.trainer_unet import _run_sigma_loop
        model = FourierUNet(**config.model)

        def run_loop(state, u1, u_gt, u_ic, key, run, step_offset, tag):
            return _run_sigma_loop(config, state, model, u1,
                                   data['grf_fine'], data['grids_fine'], u_gt, u_ic,
                                   sigmas, key, run, step_offset, tag, mode, is_fine=False)
        return model, config.x_dim_fine, run_loop

    if model_name == 'cvit':
        from ks.trainer_cvit import _run_sigma_loop
        t_arr = np.linspace(0, config.t_interval, config.nt)
        x_fine = np.linspace(config.x0, config.x1, config.nx_fine, endpoint=False)
        adapter = CVitAdapter(CVit(**config.model), jnp.array(t_arr), jnp.array(x_fine))
    else:  # mlp: normalised coords, as in trainer_mlp
        from ks.trainer_mlp import _run_sigma_loop
        t_norm = np.linspace(0.0, 1.0, config.nt)
        x_norm_f = np.linspace(0.0, 1.0, config.nx_fine, endpoint=False)
        adapter = MlpAdapter(FourierMlp(**config.model), jnp.array(t_norm), jnp.array(x_norm_f))

    def run_loop(state, u1, u_gt, u_ic, key, run, step_offset, tag):
        return _run_sigma_loop(config, state, data['grf_fine'], u_gt, u_ic, u1,
                               sigmas, key, run, step_offset, tag, mode)
    return adapter, config.x_dim_fine, run_loop


config = importlib.import_module(f'ks.configs.{model_name}').get_config(mode)
config.seed = seed
L = config.x1 - config.x0

data = pde.setup(config)
sigmas = exp_sigma_schedule(config.T, sigma_min=config.sigma_min, sigma_max=config.sigma_max)
init_module, init_shape, run_loop = build_fine(model_name, config, data, sigmas)
key = random.PRNGKey(config.seed)
run = _NoRun()

u_gt_ic = data['u_ic0']
u_ic_f = data['u_ic_fine']
nt_stride = (config.nt_full - 1) // (config.nt - 1)
steps_per_stage = config.T * config.K

u_total_f, u_gt_total_f = [], []
t0 = time.time()
for w in range(config.n_windows):
    print(f'\n{"=" * 60}\n  {model_name.upper()} single-res | window {w} / {config.n_windows - 1}\n{"=" * 60}')

    u_gt_full, _, _ = pde.generate_gt(
        u_gt_ic, config.t_interval, config.nt_full, config.nx_full,
        L=L, alpha=float(config.alpha), beta=float(config.beta), gamma=float(config.gamma))
    u_gt_ic = u_gt_full[-1, :]
    u_gt_f = jnp.array(u_gt_full[::nt_stride, ::data['stride_fine']], dtype=jnp.float32)

    # fresh model on the fine grid, u1 = tiled IC
    state_f, _ = create_train_state(random.PRNGKey(config.seed + w), init_module,
                                    config, jnp.ones(init_shape, dtype=jnp.float32))
    u1_f = jnp.tile(u_ic_f[None, None, :, None], (1, config.nt, 1, 1))

    state_f, _, u_pred_f, _, _, key = run_loop(
        state_f, u1_f, u_gt_f, u_ic_f, key, run, w * steps_per_stage, f'[Single W{w:02d}] ')

    u_ic_f = u_pred_f[-1, :]
    u_total_f.append(np.array(u_pred_f))
    u_gt_total_f.append(np.array(u_gt_f))
    w_err = float(np.linalg.norm(u_total_f[-1] - u_gt_total_f[-1]) / np.linalg.norm(u_gt_total_f[-1]))
    print(f'  window {w:02d} fine error: {w_err:.3e}   (elapsed {(time.time() - t0) / 60:.1f} min)')

err_single = trajectory_error(u_total_f, u_gt_total_f)
print(f'\n{"=" * 60}\n  {model_name.upper()} | {mode} | seed {seed} | single-res ({config.nx_fine})\n{"=" * 60}')
print(f'  single-res error      : {err_single:.4e}')

cur_path = os.path.join(curriculum_dir, f'{model_name}_{mode}_seed{seed}.npz')
if os.path.exists(cur_path):
    cur = np.load(cur_path)
    err_cur = trajectory_error(list(cur['u_total_f']), list(cur['u_gt_total_f']))
    print(f'  curriculum error      : {err_cur:.4e}   ({cur_path})')
    print(f'  single / curriculum   : {err_single / err_cur:.2f}x')
else:
    print(f'  (no curriculum result at {cur_path})')

path = os.path.join(save_dir, f'{model_name}_{mode}_single{config.nx_fine}_seed{seed}.npz')
np.savez(path,
         u_total_f=np.stack(u_total_f),
         u_gt_total_f=np.stack(u_gt_total_f))
print(f'  Saved to {path}')
