"""
KS training loop (FNO) with curriculum learning (coarse → fine per window).

Each time window runs two stages:
    Stage 1  coarse grid (nt × nx_coarse): fresh model state
    Stage 2  fine grid   (nt × nx_fine):   warm-start from coarse params,
             u1 initialised via spectral upsampling of the coarse u1

Training modes
--------------
sd          GRF noise injected into u_s each sigma step; u1 updated each sigma step.
sd_no_noise u_s = concat([u1, grids]) each sigma step (no noise); u1 updated.
baseline    u_s fixed once before sigma loop; direct prediction (no u1 addition);
            no loss_u term; u1 not updated.

ScalePINN is toggled via config.use_scale_pinn.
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


# ---------------------------------------------------------------------------
# Inner sigma loop (one stage of one window)
# ---------------------------------------------------------------------------

def _run_sigma_loop(config, state, model, u1, grf, grids, u_gt, u_ic,
                    sigmas, key, run, step_offset, tag, mode):
    """
    Run the sigma schedule + K inner steps for a single training stage.

    Args:
        config       : ml_collections.ConfigDict
        state        : current TrainState
        model        : instantiated model (for u1 refinement)
        u1           : (1, nt, nx, 1) current reference field
        grf          : GaussianRandomField for this resolution (unused for baseline)
        grids        : (1, nt, nx, 2) coordinate grid
        u_gt         : (nt, nx) ground truth for this window/stage
        u_ic         : (nx,) initial condition for IC loss term
        sigmas       : (T,) sigma schedule
        key          : JAX PRNGKey
        run          : active wandb run
        step_offset  : int — global step offset for wandb logging
        tag          : str — prefix for console output
        mode         : 'sd' | 'sd_no_noise' | 'baseline'

    Returns:
        state, u1, u_pred, loss_log, error_log, key
    """
    L = config.x1 - config.x0
    alpha = config.alpha
    beta = config.beta
    gamma = config.gamma
    T = config.t_interval

    loss_log = []
    error_log = []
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

        # Initialise u_prev from current model prediction at start of each sigma step
        if config.use_scale_pinn:
            fno_out = state.apply_fn(state.params, u_s)
            if mode == 'baseline':
                u_prev = fno_out[0, :, :, 0]
            else:
                u_prev = (fno_out + u1)[0, :, :, 0]

        start = time.time()
        for k in range(config.K):
            if mode == 'baseline':
                if config.use_scale_pinn:
                    state, loss, u_prev = pde._train_step_scale_baseline(
                        state, u_s, u_ic, alpha, beta, gamma, T, L,
                        u_prev, config.tau_sc, config.tau_alpha, config.gamma_sc)
                else:
                    state, loss = pde._train_step_baseline(
                        state, u_s, u_ic, alpha, beta, gamma, T, L)
            else:
                if config.use_scale_pinn:
                    state, loss, u_prev = pde._train_step_scale_sd(
                        state, u_s, u1, u_ic, alpha, beta, gamma, T, L,
                        u_prev, config.tau_sc, config.tau_alpha, config.gamma_sc)
                else:
                    state, loss = pde._train_step_sd(
                        state, u_s, u1, u_ic, alpha, beta, gamma, T, L)

            if k % 200 == 0:
                if mode == 'baseline':
                    error, u_pred, loss_res = pde._test_baseline(
                        state, u_s, u_gt, alpha, beta, gamma, T, L)
                else:
                    error, u_pred, loss_res = pde._test_sd(
                        state, u_s, u1, u_gt, alpha, beta, gamma, T, L)

                loss_log.append(float(loss))
                error_log.append(float(error))

                run.log({
                    'train_loss': float(loss),
                    'test_error': float(error),
                    'loss_res': float(loss_res),
                }, step=step_offset + n * config.K + k)

                elapsed = time.time() - start
                print(f'{tag}step {step_offset + n * config.K + k:6d}  '
                      f'loss {loss:.3e}  error {error:.3e}  time {elapsed:.2f}s sigma {sigma:.3e}')
                start = time.time()

        # u1 update: only for sd and sd_no_noise
        if mode != 'baseline':
            delta = model.apply(state.params, u_s)
            u1 = u1 + delta

    return state, u1, u_pred, loss_log, error_log, key


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(config, model, mode='sd'):
    """
    Run curriculum KS training over all time windows.

    Args:
        config : ml_collections.ConfigDict
        model  : instantiated FNO2d
        mode   : 'sd' | 'sd_no_noise' | 'baseline'

    Returns:
        u_total_c, u_total_f         : list of (nt, nx) per-window predictions
        u_gt_total_c, u_gt_total_f   : list of (nt, nx) per-window ground truths
        loss_logs_c, loss_logs_f     : list of loss curves (one per window)
        error_logs_c, error_logs_f   : list of error curves (one per window)
    """
    key = random.PRNGKey(config.seed)
    L = config.x1 - config.x0

    # Pre-create wandb runs so each stage can resume its own run every window
    _r = wandb.init(project=config.wandb.project, name=config.wandb.name_coarse)
    coarse_run_id = _r.id
    _r.finish()
    _r = wandb.init(project=config.wandb.project, name=config.wandb.name_fine)
    fine_run_id = _r.id
    _r.finish()

    data = pde.setup(config)
    sigmas = exp_sigma_schedule(config.T, sigma_min=config.sigma_min,
                                sigma_max=config.sigma_max)

    u_gt_ic = data['u_ic0']       # numpy (nx_full,) — full-res IC for GT solver
    u_ic_c = data['u_ic_coarse']  # jax   (nx_coarse,)
    u_ic_f = data['u_ic_fine']    # jax   (nx_fine,)

    # Stride for time subsampling of the full GT (nt_full → nt)
    nt_stride = (config.nt_full - 1) // (config.nt - 1)
    # Spatial stride ratio between fine and coarse (for IC downsampling)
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

        # Generate ground truth for this window
        u_gt_full, _, _ = pde.generate_gt(
            u_gt_ic, config.t_interval, config.nt_full, config.nx_full,
            L=L, alpha=float(config.alpha), beta=float(config.beta),
            gamma=float(config.gamma))
        u_gt_ic = u_gt_full[-1, :]  # full-res IC for next window

        u_gt_c = jnp.array(u_gt_full[::nt_stride, ::data['stride_coarse']],
                            dtype=jnp.float32)
        u_gt_f = jnp.array(u_gt_full[::nt_stride, ::data['stride_fine']],
                            dtype=jnp.float32)

        # ---- Stage 1: Coarse -------------------------------------------- #
        state_c, _ = create_train_state(
            random.PRNGKey(config.seed + w), model, config,
            jnp.ones(config.x_dim_coarse, dtype=jnp.float32))

        u1_c = jnp.tile(u_ic_c[None, None, :, None], (1, config.nt, 1, 1))

        run_c = wandb.init(project=config.wandb.project,
                           id=coarse_run_id, resume='allow')
        state_c, u1_c, u_pred_c, lc, ec, key = _run_sigma_loop(
            config, state_c, model, u1_c,
            data['grf_coarse'], data['grids_coarse'], u_gt_c, u_ic_c,
            sigmas, key, run_c, w * steps_per_stage, f'[Coarse W{w:02d}] ', mode)
        run_c.finish()

        # ---- Spectral upsample: coarse u1 → fine resolution -------------- #
        u1_f_init = upsample_spectral(u1_c, config.nx_fine)
        print(f'  [W{w:02d}] Upsampled u1: {u1_c.shape} -> {u1_f_init.shape}')

        # ---- Stage 2: Fine (warm-start from coarse params) --------------- #
        state_f, _ = create_train_state(
            random.PRNGKey(config.seed + w), model, config,
            jnp.ones(config.x_dim_fine, dtype=jnp.float32))
        state_f = state_f.replace(params=state_c.params)

        run_f = wandb.init(project=config.wandb.project,
                           id=fine_run_id, resume='allow')
        state_f, _, u_pred_f, lf, ef, key = _run_sigma_loop(
            config, state_f, model, u1_f_init,
            data['grf_fine'], data['grids_fine'], u_gt_f, u_ic_f,
            sigmas, key, run_f, w * steps_per_stage, f'[Fine   W{w:02d}] ', mode)
        run_f.finish()

        # ---- Advance IC for next window ---------------------------------- #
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
