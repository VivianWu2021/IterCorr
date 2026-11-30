"""
KS training loop (FourierUNet) with curriculum learning (coarse → fine per window).

UNet-specific forward-pass rules
---------------------------------
Coarse stage (51 × 128):
    pad nt: 51 → PAD_NT=52  →  UNet  →  unpad 52 → 51
    u_pred = unet_out + u1

Fine stage (51 × 256):
    pad nt: 51 → PAD_NT=52  →  UNet (directly on the fine grid)  →  unpad 52 → 51
    u_pred = unet_out + u1

The fine stage warm-starts from the coarse-stage weights; the UNet is applied
directly on the fine grid (no spatial down/upsampling).

Modes and ScalePINN behave the same as in the FNO trainer.
"""

import time
import jax.numpy as jnp
from jax import random
import numpy as np
import wandb

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import exp_sigma_schedule, create_train_state, upsample_spectral
from ks import pde
from ks.pde import PAD_NT


# ---------------------------------------------------------------------------
# Helpers: UNet forward pass (called from Python, not inside JIT)
# ---------------------------------------------------------------------------

def _unet_apply(model, state, u_s):
    """pad nt → UNet → unpad (same for coarse and fine stage).
    Returns (1, nt, nx, 1)."""
    nt = u_s.shape[1]
    u_s_pad = jnp.pad(u_s, ((0, 0), (0, PAD_NT - nt), (0, 0), (0, 0)))
    out_pad = model.apply(state.params, u_s_pad)
    return out_pad[:, :nt, :, :]


# ---------------------------------------------------------------------------
# Inner sigma loop
# ---------------------------------------------------------------------------

def _run_sigma_loop(config, state, model, u1, grf, grids, u_gt, u_ic,
                    sigmas, key, run, step_offset, tag, mode, is_fine):
    """
    Run the sigma schedule + K inner steps for one training stage (UNet).

    Args:
        config       : ml_collections.ConfigDict
        state        : current TrainState
        model        : instantiated FourierUNet
        u1           : (1, nt, nx, 1) current reference field
        grf          : GaussianRandomField (unused for baseline)
        grids        : (1, nt, nx, 2) coordinate grid
        u_gt         : (nt, nx) ground truth
        u_ic         : (nx,) initial condition
        sigmas       : (T,) sigma schedule
        key          : JAX PRNGKey
        run          : active wandb run
        step_offset  : int
        tag          : str prefix for console output
        mode         : 'sd' | 'sd_no_noise' | 'baseline'
        is_fine      : True for fine stage (nx=256), False for coarse (nx=128)

    Returns:
        state, u1, u_pred, loss_log, error_log, key
    """
    L = config.x1 - config.x0
    alpha, beta, gamma = config.alpha, config.beta, config.gamma
    T = config.t_interval

    # Select JIT-compiled functions once
    if mode == 'baseline':
        if is_fine:
            _train = (pde._train_step_unet_fine_scale_baseline if config.use_scale_pinn
                      else pde._train_step_unet_fine_baseline)
            _test = pde._test_unet_fine_baseline
        else:
            _train = (pde._train_step_unet_scale_baseline if config.use_scale_pinn
                      else pde._train_step_unet_baseline)
            _test = pde._test_unet_baseline
    else:
        if is_fine:
            _train = (pde._train_step_unet_fine_scale_sd if config.use_scale_pinn
                      else pde._train_step_unet_fine_sd)
            _test = pde._test_unet_fine_sd
        else:
            _train = (pde._train_step_unet_scale_sd if config.use_scale_pinn
                      else pde._train_step_unet_sd)
            _test = pde._test_unet_sd

    loss_log, error_log = [], []
    u_pred = None

    # baseline: fix u_s once before the sigma loop
    if mode == 'baseline':
        u_s_fixed = jnp.concatenate([u1, grids], axis=-1)

    for n, sigma in enumerate(sigmas):
        sigma = float(sigma)
        key, subkey = random.split(key)

        if mode == 'sd':
            if sigma > 0:
                noise = grf.sample(subkey, 1)[..., None]
                u_field = u1 + noise * sigma
            else:
                u_field = u1
            u_s = jnp.concatenate([u_field, grids], axis=-1)
        elif mode == 'sd_no_noise':
            u_s = jnp.concatenate([u1, grids], axis=-1)
        else:  # baseline
            u_s = u_s_fixed

        # ScalePINN: init u_prev from current model prediction
        if config.use_scale_pinn:
            out = _unet_apply(model, state, u_s)
            if mode == 'baseline':
                u_prev = out[0, :, :, 0]
            else:
                u_prev = (out + u1)[0, :, :, 0]

        start = time.time()
        for k in range(config.K):
            if config.use_scale_pinn:
                if mode == 'baseline':
                    state, loss, u_prev = _train(
                        state, u_s, u_ic, alpha, beta, gamma, T, L,
                        u_prev, config.tau_sc, config.tau_alpha, config.gamma_sc)
                else:
                    state, loss, u_prev = _train(
                        state, u_s, u1, u_ic, alpha, beta, gamma, T, L,
                        u_prev, config.tau_sc, config.tau_alpha, config.gamma_sc)
            else:
                if mode == 'baseline':
                    state, loss = _train(state, u_s, u_ic, alpha, beta, gamma, T, L)
                else:
                    state, loss = _train(state, u_s, u1, u_ic, alpha, beta, gamma, T, L)

            if k % 200 == 0:
                if mode == 'baseline':
                    error, u_pred, loss_res = _test(
                        state, u_s, u_gt, alpha, beta, gamma, T, L)
                else:
                    error, u_pred, loss_res = _test(
                        state, u_s, u1, u_gt, alpha, beta, gamma, T, L)

                loss_log.append(float(loss))
                error_log.append(float(error))

                run.log({'train_loss': float(loss), 'test_error': float(error),
                         'loss_res': float(loss_res)},
                        step=step_offset + n * config.K + k)

                elapsed = time.time() - start
                print(f'{tag}step {step_offset + n * config.K + k:6d}  '
                      f'loss {loss:.3e}  error {error:.3e}  time {elapsed:.2f}s sigma {sigma:.3e}')
                start = time.time()

        # u1 update: sd and sd_no_noise only
        if mode != 'baseline':
            delta = _unet_apply(model, state, u_s)
            u1 = u1 + delta

    return state, u1, u_pred, loss_log, error_log, key


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(config, model, mode='sd'):
    """
    Run curriculum KS training (FourierUNet) over all time windows.

    Coarse stage runs the UNet on the coarse grid (128); the fine stage
    warm-starts from the coarse weights and runs the UNet directly on the
    fine grid (256).

    Args:
        config : ml_collections.ConfigDict  (from ks/configs/unet.py)
        model  : instantiated FourierUNet
        mode   : 'sd' | 'sd_no_noise' | 'baseline'

    Returns:
        u_total_c, u_total_f         : list of (nt, nx) per-window predictions
        u_gt_total_c, u_gt_total_f   : list of (nt, nx) per-window ground truths
        loss_logs_c, loss_logs_f     : list of loss curves
        error_logs_c, error_logs_f   : list of error curves
    """
    key = random.PRNGKey(config.seed)
    L = config.x1 - config.x0

    # Pre-create wandb runs
    _r = wandb.init(project=config.wandb.project, name=config.wandb.name_coarse)
    coarse_run_id = _r.id
    _r.finish()
    _r = wandb.init(project=config.wandb.project, name=config.wandb.name_fine)
    fine_run_id = _r.id
    _r.finish()

    data = pde.setup(config)
    sigmas = exp_sigma_schedule(config.T, sigma_min=config.sigma_min,
                                sigma_max=config.sigma_max)

    u_gt_ic = data['u_ic0']
    u_ic_c = data['u_ic_coarse']
    u_ic_f = data['u_ic_fine']

    nt_stride = (config.nt_full - 1) // (config.nt - 1)
    stride_ratio = config.nx_fine // config.nx_coarse
    steps_per_stage = config.T * config.K

    u_total_c, u_total_f = [], []
    u_gt_total_c, u_gt_total_f = [], []
    loss_logs_c, loss_logs_f = [], []
    error_logs_c, error_logs_f = [], []

    for w in range(config.n_windows):
        print(f'\n{"=" * 60}')
        print(f'  Window {w} / {config.n_windows - 1}')
        print(f'{"=" * 60}')

        # Ground truth
        u_gt_full, _, _ = pde.generate_gt(
            u_gt_ic, config.t_interval, config.nt_full, config.nx_full,
            L=L, alpha=float(config.alpha), beta=float(config.beta),
            gamma=float(config.gamma))
        u_gt_ic = u_gt_full[-1, :]

        u_gt_c = jnp.array(u_gt_full[::nt_stride, ::data['stride_coarse']], dtype=jnp.float32)
        u_gt_f = jnp.array(u_gt_full[::nt_stride, ::data['stride_fine']], dtype=jnp.float32)

        # Stage 1: Coarse (51 × 128)
        # UNet initialized with coarse x_dim (PAD_NT × nx_coarse).
        state_c, _ = create_train_state(
            random.PRNGKey(config.seed + w), model, config,
            jnp.ones(config.x_dim_coarse, dtype=jnp.float32))

        u1_c = jnp.tile(u_ic_c[None, None, :, None], (1, config.nt, 1, 1))

        run_c = wandb.init(project=config.wandb.project, id=coarse_run_id, resume='allow')
        state_c, u1_c, u_pred_c, lc, ec, key = _run_sigma_loop(
            config, state_c, model, u1_c,
            data['grf_coarse'], data['grids_coarse'], u_gt_c, u_ic_c,
            sigmas, key, run_c, w * steps_per_stage, f'[Coarse W{w:02d}] ', mode, is_fine=False)
        run_c.finish()

        # Spectral upsample u1: (1, nt, 128, 1) → (1, nt, 256, 1)
        u1_f_init = upsample_spectral(u1_c, config.nx_fine)
        print(f'  [W{w:02d}] Upsampled u1: {u1_c.shape} -> {u1_f_init.shape}')

        # Stage 2: Fine (51 × 256), warm-start from coarse params.
        # Init shape only builds the param tree; params are replaced by the coarse ones.
        state_f, _ = create_train_state(
            random.PRNGKey(config.seed + w), model, config,
            jnp.ones(config.x_dim_coarse, dtype=jnp.float32))
        state_f = state_f.replace(params=state_c.params)

        run_f = wandb.init(project=config.wandb.project, id=fine_run_id, resume='allow')
        state_f, _, u_pred_f, lf, ef, key = _run_sigma_loop(
            config, state_f, model, u1_f_init,
            data['grf_fine'], data['grids_fine'], u_gt_f, u_ic_f,
            sigmas, key, run_f, w * steps_per_stage, f'[Fine   W{w:02d}] ', mode, is_fine=True)
        run_f.finish()

        # Advance IC for next window
        u_ic_c = u_pred_f[-1, ::stride_ratio]
        u_ic_f = u_pred_f[-1, :]

        u_total_c.append(np.array(u_pred_c))
        u_total_f.append(np.array(u_pred_f))
        u_gt_total_c.append(np.array(u_gt_c))
        u_gt_total_f.append(np.array(u_gt_f))
        loss_logs_c.append(lc)
        loss_logs_f.append(lf)
        error_logs_c.append(ec)
        error_logs_f.append(ef)

        # Cumulative fine rel L2 over windows 0..w: drop the last frame of each
        # earlier window (it overlaps the next window's first frame), keep window w whole
        u_total_concat = np.concatenate([u[:-1] for u in u_total_f[:-1]] + [u_total_f[-1]], axis=0)
        u_gt_total_concat = np.concatenate([u[:-1] for u in u_gt_total_f[:-1]] + [u_gt_total_f[-1]], axis=0)
        error_l2 = np.linalg.norm(u_total_concat - u_gt_total_concat) / np.linalg.norm(u_gt_total_concat)
        print(f'  [W{w:02d}] cumulative fine rel L2 (windows 0..{w}): {error_l2:.4e}')

    return (u_total_c, u_total_f,
            u_gt_total_c, u_gt_total_f,
            loss_logs_c, loss_logs_f,
            error_logs_c, error_logs_f)
