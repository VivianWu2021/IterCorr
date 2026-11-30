"""
KdV CViT training loop — two phases.

Phase 1: train on [0, T_phase1] (nt=126) using CVitAdapter with phase-1 time grid.
Phase 2: extend u1 to [0, t_interval] (nt=251), reset optimizer (lr=phase2_init),
         swap to CVitAdapter with full time grid.
         First sigma of phase 2 gets K*10 inner steps.

CVit takes u_s with 1 channel only (no grid concat); the coordinate grid is
baked into the CVitAdapter at construction time.

Training modes
--------------
sd          GRF noise injected into u_s; u1 updated after each sigma step.
sd_no_noise u_s = u1 (no noise); u1 updated after each sigma step.
baseline    u_s fixed once (IC-tiled, 1 ch); direct model prediction;
            no u1 addition; no loss_u; u1 not updated.

In phase 2 (sd and sd_no_noise), both the noise and the u1 update are
multiplied by a time mask: weight 1 on the new tail (t > T_phase1), and a
weight on the phase-1 segment that ramps from 0 to 1 over the first 35% of
the sigma steps.
"""

import time
import numpy as np
import optax
import jax.numpy as jnp
from jax import random
from flax.training import train_state as ts_lib
import wandb

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import CVit, CVitAdapter, exp_sigma_schedule, create_train_state
from kdv import pde


def train(config, pde_data, mode='sd'):
    """
    Two-phase KdV CViT training.

    Args:
        config   : ml_collections.ConfigDict
        pde_data : dict returned by pde.setup(config)
        mode     : 'sd' | 'sd_no_noise' | 'baseline'

    Returns:
        u_pred    : (nt, nx) numpy array — final phase-2 prediction
        loss_log  : list of floats
        error_log : list of floats
    """
    key = random.PRNGKey(config.seed)
    L         = config.x1 - config.x0
    eta       = config.eta
    mu        = config.mu
    tol       = config.tol
    num_group = config.num_group
    lambda_ic = config.lambda_ic
    lambda_u  = config.lambda_u

    u_gt_p1 = pde_data['u_gt_p1']
    u_gt_p2 = pde_data['u_gt_p2']
    u_ic    = pde_data['u_ic']
    grf_p1  = pde_data['grf_p1']
    grf_p2  = pde_data['grf_p2']

    # ── Coordinate arrays for CVitAdapter ───────────────────────────────────
    # Match the downsampled GT grids: t in [0, T], x in [0, L) periodic
    t_p1_ds = jnp.linspace(0.0, config.T_phase1, config.nt_phase1)
    t_ds    = jnp.linspace(0.0, config.t_interval, config.nt)
    x_ds    = L * jnp.arange(config.nx) / config.nx   # [0, L) periodic

    # ── CVit model + per-phase adapters (shared params) ──────────────────────
    cvit    = CVit(**config.model)
    model_c = CVitAdapter(cvit, t_p1_ds, x_ds)   # phase 1
    model_f = CVitAdapter(cvit, t_ds,    x_ds)   # phase 2

    # ── Model initialisation ─────────────────────────────────────────────────
    # Init with config.x_dim = [1, nt, nx, 1] (phase-2 shape); CVit resizes
    # internally to grid_size so shape only affects the patch-embed conv.
    state, _ = create_train_state(
        random.PRNGKey(config.seed), model_c, config,
        jnp.ones(config.x_dim, dtype=jnp.float32))

    # ── Sigma schedules ──────────────────────────────────────────────────────
    sigmas_p1 = exp_sigma_schedule(config.T_sigmas_p1,
                                   sigma_min=config.sigma_min,
                                   sigma_max=config.sigma_max)
    sigmas_p2 = exp_sigma_schedule(config.T_sigmas,
                                   sigma_min=config.sigma_min,
                                   sigma_max=config.sigma_max)

    # ── Initial u1 ───────────────────────────────────────────────────────────
    u1 = jnp.tile(u_ic[None, None, :, None], (1, config.nt_phase1, 1, 1))

    loss_log  = []
    error_log = []
    u_pred    = None

    run = wandb.init(project=config.wandb.project, name=config.wandb.name)

    # ════════════════════════════════════════════════════════════════════════
    # PHASE 1: [0, T_phase1]  nt=126
    # ════════════════════════════════════════════════════════════════════════
    print('=' * 60)
    print('PHASE 1: training on [0, {:.1f}]  (nt={})'.format(
        config.T_phase1, config.nt_phase1))
    print('=' * 60)

    if mode == 'baseline':
        u_s_p1 = jnp.tile(u_ic[None, None, :, None], (1, config.nt_phase1, 1, 1))

    wstep = 0
    start = time.time()

    for n, s in enumerate(sigmas_p1):
        sigma = float(s)
        key, subkey = random.split(key)

        if mode == 'sd':
            if sigma > 0:
                noise =  grf_p1.sample(subkey, 1)[..., None]
                u_field = u1 + noise * sigma
            else:
                u_field = u1
            u_s = u_field
        elif mode == 'sd_no_noise':
            u_s = u1
        else:  # baseline
            u_s = u_s_p1

        for k in range(config.K):
            if mode == 'baseline':
                state, loss = pde._train_step_baseline(
                    state, u_s, u_ic, eta, mu, config.T_phase1, L,
                    tol, num_group, lambda_ic)
            else:
                state, loss = pde._train_step_sd(
                    state, u_s, u1, u_ic, eta, mu, config.T_phase1, L,
                    tol, num_group, lambda_ic, lambda_u)

            if k % 200 == 0:
                if mode == 'baseline':
                    error, u_pred, loss_res = pde._test_baseline(
                        state, u_s, u_gt_p1, u_ic, eta, mu, config.T_phase1, L)
                else:
                    error, u_pred, loss_res, _ = pde._test_sd(
                        state, u_s, u1, u_gt_p1, u_ic, eta, mu, config.T_phase1, L)

                elapsed = time.time() - start
                print('P1 step {:6d} | loss {:.3e} | loss_res {:.3e} | '
                      'error {:.3e} | time {:.1f}s | sigma {:.3e}'.format(
                          wstep + k, float(loss), float(loss_res),
                          float(error), elapsed, sigma))
                loss_log.append(float(loss))
                error_log.append(float(error))
                run.log({'train_loss': float(loss), 'test_error': float(error),
                         'loss_res': float(loss_res)}, step=wstep + k)
                start = time.time()

        wstep += config.K

        # u1 update
        if mode != 'baseline':
            u1_delta = state.apply_fn(state.params, u_s)
            u1 = u1 + u1_delta

    # ════════════════════════════════════════════════════════════════════════
    # PHASE TRANSITION: swap adapter, reset optimizer, extend u1
    # ════════════════════════════════════════════════════════════════════════
    lr_new = optax.exponential_decay(
        init_value=config.lr.phase2_init,
        transition_steps=config.lr.transition_steps,
        decay_rate=config.lr.decay_rate,
    )
    tx_new = optax.chain(
        optax.clip_by_global_norm(config.optim.clip_norm),
        optax.adamw(lr_new, weight_decay=config.optim.weight_decay),
    )
    # Switch apply_fn to phase-2 adapter (same params, new coordinate grid)
    state = ts_lib.TrainState.create(
        apply_fn=model_f.apply,
        params=state.params,
        tx=tx_new,
    )

    extra = config.nt - config.nt_phase1
    u1_tail = jnp.tile(u1[:, -1:, :, :], (1, extra, 1, 1))
    u1 = jnp.concatenate([u1, u1_tail], axis=1)  # (1, nt, nx, 1)

    # ════════════════════════════════════════════════════════════════════════
    # PHASE 2: [0, t_interval]  nt=251
    # ════════════════════════════════════════════════════════════════════════
    print('\n' + '=' * 60)
    print('PHASE 2: training on [0, {:.1f}]  (nt={})'.format(
        config.t_interval, config.nt))
    print('=' * 60)

    if mode == 'baseline':
        u_s_p2 = jnp.tile(u_ic[None, None, :, None], (1, config.nt, 1, 1))

    start = time.time()

    for n, s in enumerate(sigmas_p2):
        sigma = float(s)
        key, subkey = random.split(key)

        if mode != 'baseline':
            # p1_weight: 0 for the first 5% of sigmas (tail-only update),
            #            linear ramp to 1 between 5% and 35%, then 1 (full-field update)
            sigma_progress = n / max(config.T_sigmas - 1, 1)
            p1_weight = jnp.clip((sigma_progress - 0.05) / 0.3, 0.0, 1.0)

            center = config.nt_phase1
            width = 3.0
            t_idx  = jnp.arange(config.nt).astype(u1.dtype)
            # tail weight is always 1; the phase-1 segment ramps from 0 to 1
            tail_part = 1.0 / (1.0 + jnp.exp(-(t_idx - center) / width))
            head_part = (1.0 - tail_part) * p1_weight
            mask = (tail_part + head_part)[None, :, None, None]

        if mode == 'sd':
            if sigma > 0:
                noise = grf_p2.sample(subkey, 1)[..., None]
                u_field = u1 + noise * sigma * mask
            else:
                u_field = u1
            u_s = u_field
        elif mode == 'sd_no_noise':
            u_s = u1
        else:  # baseline
            u_s = u_s_p2

        K_this = config.K * 10 if n == 0 else config.K

        for k in range(K_this):
            if mode == 'baseline':
                state, loss = pde._train_step_baseline(
                    state, u_s, u_ic, eta, mu, config.t_interval, L,
                    tol, num_group, lambda_ic)
            else:
                state, loss = pde._train_step_sd(
                    state, u_s, u1, u_ic, eta, mu, config.t_interval, L,
                    tol, num_group, lambda_ic, lambda_u)

            if k % 200 == 0:
                if mode == 'baseline':
                    error, u_pred, loss_res = pde._test_baseline(
                        state, u_s, u_gt_p2, u_ic, eta, mu, config.t_interval, L)
                else:
                    error, u_pred, loss_res, _ = pde._test_sd(
                        state, u_s, u1, u_gt_p2, u_ic, eta, mu, config.t_interval, L)

                elapsed = time.time() - start
                print('P2 step {:6d} | loss {:.3e} | loss_res {:.3e} | '
                      'error {:.3e} | time {:.1f}s | sigma {:.3e}'.format(
                          wstep + k, float(loss), float(loss_res),
                          float(error), elapsed, sigma))
                loss_log.append(float(loss))
                error_log.append(float(error))
                run.log({'train_loss': float(loss), 'test_error': float(error),
                         'loss_res': float(loss_res)}, step=wstep + k)
                start = time.time()

        wstep += K_this

        # u1 update
        if mode != 'baseline':
            u1_delta = state.apply_fn(state.params, u_s)
            u1 = u1 + u1_delta * mask
            print("u1 updated result, error to GT: {:.4e}".format(
                jnp.linalg.norm(u1[0, :, :, 0] - u_gt_p2) / jnp.linalg.norm(u_gt_p2)))

    run.finish()
    return np.array(u_pred), loss_log, error_log
