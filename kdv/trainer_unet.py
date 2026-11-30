"""
KdV UNet training loop — two phases.

Phase 1: train on [0, T_phase1] (nt=126 → padded to 128 inside UNet).
Phase 2: extend u1 to [0, t_interval] (nt=251 → padded to 256), reset optimizer (lr=1e-4).
         First sigma of phase 2 gets K*10 inner steps.

u1 update uses pad → UNet → unpad so the UNet sees a conformant input.

Training modes
--------------
sd          GRF noise injected into u_s; u1 updated after each sigma step.
sd_no_noise u_s = concat([u1, grids]) (no noise); u1 updated after each sigma step.
baseline    u_s fixed once (IC-tiled field + grids); direct model prediction;
            no u1 addition; no loss_u; u1 not updated.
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
from src import exp_sigma_schedule, create_train_state
from kdv import pde
from kdv.pde import PAD_NT_P1, PAD_NT_P2


def train(config, model, pde_data, mode='sd'):
    """
    Two-phase KdV UNet training.

    Args:
        config   : ml_collections.ConfigDict
        model    : FourierUNet instance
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

    u_gt_p1  = pde_data['u_gt_p1']
    u_gt_p2  = pde_data['u_gt_p2']
    u_ic     = pde_data['u_ic']
    grids_p1 = pde_data['grids_p1']
    grids_p2 = pde_data['grids_p2']
    grf_p1   = pde_data['grf_p1']
    grf_p2   = pde_data['grf_p2']

    # ── Model initialisation (use padded phase-2 shape for init) ────────────
    state, _ = create_train_state(
        random.PRNGKey(config.seed), model, config,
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
    # PHASE 1: [0, T_phase1]  nt=126  padded to PAD_NT_P1=128
    # ════════════════════════════════════════════════════════════════════════
    print('=' * 60)
    print('PHASE 1: training on [0, {:.1f}]  (nt={}, pad to {})'.format(
        config.T_phase1, config.nt_phase1, PAD_NT_P1))
    print('=' * 60)

    if mode == 'baseline':
        u_s_p1 = jnp.concatenate([u1, grids_p1], axis=-1)

    wstep = 0
    start = time.time()

    for n, s in enumerate(sigmas_p1):
        sigma = float(s)
        key, subkey = random.split(key)

        if mode == 'sd':
            if sigma > 0:
                noise = grf_p1.sample(subkey, 1)[..., None]
                u_field = u1 + noise * sigma
            else:
                u_field = u1
            u_s = jnp.concatenate([u_field, grids_p1], axis=-1)
        elif mode == 'sd_no_noise':
            u_s = jnp.concatenate([u1, grids_p1], axis=-1)
        else:  # baseline
            u_s = u_s_p1

        for k in range(config.K):
            if mode == 'baseline':
                state, loss = pde._train_step_unet_p1_baseline(
                    state, u_s, u_ic, eta, mu, config.T_phase1, L,
                    tol, num_group, lambda_ic)
            else:
                state, loss = pde._train_step_unet_p1_sd(
                    state, u_s, u1, u_ic, eta, mu, config.T_phase1, L,
                    tol, num_group, lambda_ic, lambda_u)

            if k % 200 == 0:
                if mode == 'baseline':
                    error, u_pred, loss_res = pde._test_unet_p1_baseline(
                        state, u_s, u_gt_p1, u_ic, eta, mu, config.T_phase1, L)
                else:
                    error, u_pred, loss_res, _ = pde._test_unet_p1_sd(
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

        # u1 update: pad → UNet → unpad
        if mode != 'baseline':
            nt_p1 = config.nt_phase1
            u_s_pad      = jnp.pad(u_s, ((0, 0), (0, PAD_NT_P1 - nt_p1), (0, 0), (0, 0)))
            u1_delta_pad = state.apply_fn(state.params, u_s_pad)
            u1_delta     = u1_delta_pad[:, :nt_p1, :, :]
            u1 = u1 + u1_delta

    # ════════════════════════════════════════════════════════════════════════
    # PHASE TRANSITION: reset optimizer, extend u1
    # ════════════════════════════════════════════════════════════════════════
    lr_new = optax.exponential_decay(
        init_value=1e-4,
        transition_steps=config.lr.transition_steps,
        decay_rate=config.lr.decay_rate,
    )
    tx_new = optax.chain(
        optax.clip_by_global_norm(config.optim.clip_norm),
        optax.adamw(lr_new, weight_decay=config.optim.weight_decay),
    )
    state = ts_lib.TrainState.create(
        apply_fn=model.apply,
        params=state.params,
        tx=tx_new,
    )

    extra = config.nt - config.nt_phase1
    u1_tail = jnp.tile(u1[:, -1:, :, :], (1, extra, 1, 1))
    u1 = jnp.concatenate([u1, u1_tail], axis=1)  # (1, nt, nx, 1)

    # ════════════════════════════════════════════════════════════════════════
    # PHASE 2: [0, t_interval]  nt=251  padded to PAD_NT_P2=256
    # ════════════════════════════════════════════════════════════════════════
    print('\n' + '=' * 60)
    print('PHASE 2: training on [0, {:.1f}]  (nt={}, pad to {})'.format(
        config.t_interval, config.nt, PAD_NT_P2))
    print('=' * 60)

    if mode == 'baseline':
        u_s_p2 = jnp.concatenate([u1, grids_p2], axis=-1)

    start = time.time()

    for n, s in enumerate(sigmas_p2):
        sigma = float(s)
        key, subkey = random.split(key)

        if mode == 'sd':
            if sigma > 0:
                noise = grf_p2.sample(subkey, 1)[..., None]
                u_field = u1 + noise * sigma
            else:
                u_field = u1
            u_s = jnp.concatenate([u_field, grids_p2], axis=-1)
        elif mode == 'sd_no_noise':
            u_s = jnp.concatenate([u1, grids_p2], axis=-1)
        else:  # baseline
            u_s = u_s_p2

        K_this = config.K * 10 if n == 0 else config.K

        for k in range(K_this):
            if mode == 'baseline':
                state, loss = pde._train_step_unet_p2_baseline(
                    state, u_s, u_ic, eta, mu, config.t_interval, L,
                    tol, num_group, lambda_ic)
            else:
                state, loss = pde._train_step_unet_p2_sd(
                    state, u_s, u1, u_ic, eta, mu, config.t_interval, L,
                    tol, num_group, lambda_ic, lambda_u)

            if k % 200 == 0:
                if mode == 'baseline':
                    error, u_pred, loss_res = pde._test_unet_p2_baseline(
                        state, u_s, u_gt_p2, u_ic, eta, mu, config.t_interval, L)
                else:
                    error, u_pred, loss_res, _ = pde._test_unet_p2_sd(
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

        # u1 update: pad → UNet → unpad
        if mode != 'baseline':
            nt_p2 = config.nt
            u_s_pad      = jnp.pad(u_s, ((0, 0), (0, PAD_NT_P2 - nt_p2), (0, 0), (0, 0)))
            u1_delta_pad = state.apply_fn(state.params, u_s_pad)
            u1_delta     = u1_delta_pad[:, :nt_p2, :, :]
            u1 = u1 + u1_delta

    run.finish()
    return np.array(u_pred), loss_log, error_log
