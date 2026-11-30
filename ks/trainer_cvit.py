"""
KS training loop (CViT) with curriculum learning (coarse → fine per window).

CViT-specific properties
-------------------------
- Input u_s: (B, nt, nx, 1) — field only, NO grid channels appended.
- CViT internally resizes input to config.model.grid_size via bilinear interpolation,
  so it is resolution-invariant. Both stages share the same CViT weights.
- Two CVitAdapters are built once (coarse and fine) and reused across all windows.
- Fine-stage warm-start is valid because CViT params are resolution-independent.
- No loss_u term: the CViT loss is residual + IC only.
- IC advancement: consistent with FNO/UNet (u_ic_c from fine prediction downsampled).
"""

import time
import numpy as np
import jax.numpy as jnp
from jax import random
import wandb

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import CVitAdapter, exp_sigma_schedule, create_train_state, upsample_spectral
from ks import pde


# ---------------------------------------------------------------------------
# Inner sigma loop
# ---------------------------------------------------------------------------

def _run_sigma_loop(config, state, grf, u_gt, u_ic, u1,
                    sigmas, key, run, step_offset, tag, mode):
    """
    Run the sigma schedule + K inner steps for one training stage (CViT).

    No grids argument: CViT takes (B, nt, nx, 1) without coordinate channels.
    u1 update uses state.apply_fn (the CVitAdapter's apply method).

    Args:
        config      : ml_collections.ConfigDict
        state       : current TrainState (apply_fn = CVitAdapter.apply)
        grf         : GaussianRandomField for this stage's resolution
        u_gt        : (nt, nx) ground truth
        u_ic        : (nx,) initial condition
        u1          : (1, nt, nx, 1) current reference field
        sigmas      : (T,) sigma schedule
        key         : JAX PRNGKey
        run         : active wandb run
        step_offset : int
        tag         : str prefix for console output
        mode        : 'sd' | 'sd_no_noise' | 'baseline'

    Returns:
        state, u1, u_pred, loss_log, error_log, key
    """
    L = config.x1 - config.x0
    alpha, beta, gamma = config.alpha, config.beta, config.gamma
    T = config.t_interval

    # Select JIT-compiled functions once
    if mode == 'baseline':
        _train = (pde._train_step_cvit_scale_baseline if config.use_scale_pinn
                  else pde._train_step_cvit_baseline)
        _test = pde._test_cvit_baseline
    else:
        _train = (pde._train_step_cvit_scale_sd if config.use_scale_pinn
                  else pde._train_step_cvit_sd)
        _test = pde._test_cvit_sd

    loss_log, error_log = [], []
    u_pred = None

    # baseline: fix u_s once before the sigma loop
    if mode == 'baseline':
        u_s_fixed = u1

    for n, sigma in enumerate(sigmas):
        sigma = float(sigma)
        key, subkey = random.split(key)

        if mode == 'sd':
            if sigma > 0:
                noise = grf.sample(subkey, 1)[..., None]
                u_s = u1 + noise * sigma
            else:
                u_s = u1
        elif mode == 'sd_no_noise':
            u_s = u1
        else:  # baseline
            u_s = u_s_fixed

        # ScalePINN: init u_prev from current model prediction
        if config.use_scale_pinn:
            out = state.apply_fn(state.params, u_s)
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
            delta = state.apply_fn(state.params, u_s)
            u1 = u1 + delta

    return state, u1, u_pred, loss_log, error_log, key


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(config, model, mode='sd'):
    """
    Run curriculum KS training (CViT) over all time windows.

    CViT is resolution-invariant (internal resize to grid_size), so coarse and
    fine stages share the same model weights. Two CVitAdapters are built once
    from the time/space coordinate arrays and reused across all windows.

    Args:
        config : ml_collections.ConfigDict  (from ks/configs/cvit.py)
        model  : instantiated CVit (NOT CVitAdapter — adapter built here)
        mode   : 'sd' | 'sd_no_noise' | 'baseline'

    Returns:
        u_total_c, u_total_f         : list of (nt, nx) per-window predictions
        u_gt_total_c, u_gt_total_f   : list of (nt, nx) per-window ground truths
        loss_logs_c, loss_logs_f     : list of loss curves
        error_logs_c, error_logs_f   : list of error curves
    """
    key = random.PRNGKey(config.seed)
    L = config.x1 - config.x0

    # Coordinate arrays (same for all windows)
    t_arr = np.linspace(0, config.t_interval, config.nt)
    x_coarse = np.linspace(config.x0, config.x1, config.nx_coarse, endpoint=False)
    x_fine = np.linspace(config.x0, config.x1, config.nx_fine, endpoint=False)

    # Build CVitAdapters: same CVit weights, different output coordinate grids
    adapter_c = CVitAdapter(model, jnp.array(t_arr), jnp.array(x_coarse))
    adapter_f = CVitAdapter(model, jnp.array(t_arr), jnp.array(x_fine))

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

        # Stage 1: Coarse (nt × nx_coarse)
        state_c, _ = create_train_state(
            random.PRNGKey(config.seed + w), adapter_c, config,
            jnp.ones(config.x_dim_coarse, dtype=jnp.float32))

        u1_c = jnp.tile(u_ic_c[None, None, :, None], (1, config.nt, 1, 1))

        run_c = wandb.init(project=config.wandb.project, id=coarse_run_id, resume='allow')
        state_c, u1_c, u_pred_c, lc, ec, key = _run_sigma_loop(
            config, state_c, data['grf_coarse'], u_gt_c, u_ic_c, u1_c,
            sigmas, key, run_c, w * steps_per_stage, f'[Coarse W{w:02d}] ', mode)
        run_c.finish()

        # Spectral upsample u1: (1, nt, nx_coarse, 1) → (1, nt, nx_fine, 1)
        u1_f_init = upsample_spectral(u1_c, config.nx_fine)
        print(f'  [W{w:02d}] Upsampled u1: {u1_c.shape} -> {u1_f_init.shape}')

        # Stage 2: Fine (nt × nx_fine) — warm-start from coarse params
        # CViT resizes to grid_size internally, so params are compatible.
        state_f, _ = create_train_state(
            random.PRNGKey(config.seed + w), adapter_f, config,
            jnp.ones(config.x_dim_fine, dtype=jnp.float32))
        state_f = state_f.replace(params=state_c.params)

        run_f = wandb.init(project=config.wandb.project, id=fine_run_id, resume='allow')
        state_f, _, u_pred_f, lf, ef, key = _run_sigma_loop(
            config, state_f, data['grf_fine'], u_gt_f, u_ic_f, u1_f_init,
            sigmas, key, run_f, w * steps_per_stage, f'[Fine   W{w:02d}] ', mode)
        run_f.finish()

        # Advance IC for next window (consistent with FNO/UNet)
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
