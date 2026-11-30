"""
KS training entry point — CViT, curriculum (coarse → fine per window).

Runs every MODES × SEEDS combination, saves one npz per run and prints the
trajectory fine rel L2 (mean / std over seeds) at the end.

Run:
    python ks/train_cvit.py
    python ks/train_cvit.py --gpu 1 --modes sd --seeds 0 1 2
"""

import os, sys, argparse
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, _ROOT)

# ------------------------------------------------------------------ #
#  Settings — edit here (or override from the command line)           #
# ------------------------------------------------------------------ #
gpu      = '0'
SEEDS    = [0]     # default seed; pass --seeds to use others
MODES    = ['sd', 'sd_no_noise', 'baseline']
save_dir = os.path.join(_ROOT, 'results', 'ks_all')
# ------------------------------------------------------------------ #

_parser = argparse.ArgumentParser()
_parser.add_argument('--gpu', default=gpu)
_parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
_parser.add_argument('--modes', nargs='+', default=MODES,
                     choices=['sd', 'sd_no_noise', 'baseline'])
_parser.add_argument('--save_dir', default=save_dir)
_args = _parser.parse_args()

os.environ['CUDA_DEVICE_ORDER']             = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES']          = _args.gpu
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

import numpy as np
import jax
jax.config.update('jax_enable_x64', True)

from src import CVit
from ks.configs.cvit import get_config
from ks.trainer_cvit import train

os.makedirs(_args.save_dir, exist_ok=True)


def trajectory_error(u_total_f, u_gt_total_f):
    """Relative L2 over the whole trajectory (all windows concatenated).
    The last frame of each window except the final one is dropped: it is the
    same time as the next window's first frame."""
    u = np.concatenate([np.asarray(x)[:-1] for x in u_total_f[:-1]] + [np.asarray(u_total_f[-1])], axis=0)
    g = np.concatenate([np.asarray(x)[:-1] for x in u_gt_total_f[:-1]] + [np.asarray(u_gt_total_f[-1])], axis=0)
    return float(np.linalg.norm(u - g) / np.linalg.norm(g))


def save_result(path, u_total_c, u_total_f, u_gt_total_c, u_gt_total_f):
    np.savez(path,
             u_total_c=np.stack(u_total_c),
             u_total_f=np.stack(u_total_f),
             u_gt_total_c=np.stack(u_gt_total_c),
             u_gt_total_f=np.stack(u_gt_total_f))
    print(f'  Saved to {path}')


summary = {}   # mode -> list of (seed, trajectory error)

for mode in _args.modes:
    for seed in _args.seeds:
        print(f'\n{"=" * 60}')
        print(f'  CViT | {mode} | seed={seed} | gpu={_args.gpu}')
        print(f'{"=" * 60}')

        config = get_config(mode)
        config.seed = seed
        config.wandb.name_coarse = f'ks_cvit_coarse_{mode}_seed{seed}'
        config.wandb.name_fine = f'ks_cvit_fine_{mode}_seed{seed}'
        model = CVit(**config.model)   # raw CViT; CVitAdapter is built inside the trainer

        (u_total_c, u_total_f,
         u_gt_total_c, u_gt_total_f,
         _, _,
         _, _) = train(config, model, mode)

        for w in range(len(u_total_f)):
            err_c = float(np.linalg.norm(u_total_c[w] - u_gt_total_c[w])
                          / np.linalg.norm(u_gt_total_c[w]))
            err_f = float(np.linalg.norm(u_total_f[w] - u_gt_total_f[w])
                          / np.linalg.norm(u_gt_total_f[w]))
            print(f'  Window {w:02d}  coarse error: {err_c:.3e}  fine error: {err_f:.3e}')

        err_traj = trajectory_error(u_total_f, u_gt_total_f)
        print(f'  Trajectory fine rel L2: {err_traj:.4e}')
        summary.setdefault(mode, []).append((seed, err_traj))

        save_path = os.path.join(_args.save_dir, f'cvit_{mode}_seed{seed}.npz')
        save_result(save_path, u_total_c, u_total_f, u_gt_total_c, u_gt_total_f)

print(f'\n{"=" * 60}')
print('  Summary (CViT): trajectory fine rel L2')
print(f'{"=" * 60}')
for mode, runs in summary.items():
    errs = np.array([e for _, e in runs])
    per_seed = '  '.join(f'{seed}: {e:.3e}' for seed, e in runs)
    print(f'{mode:>12}  mean {errs.mean():.3e}  std {errs.std():.3e}   ({per_seed})')
