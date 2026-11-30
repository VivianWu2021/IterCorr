"""
KdV Fourier-MLP training loop — two phases.

Phase 1: train on [0, T_phase1] (nt=126) using MlpAdapter with phase-1 time grid.
Phase 2: extend u1 to [0, t_interval] (nt=251), reset optimizer (lr=phase2_init),
         swap to MlpAdapter with full time grid.
         First sigma of phase 2 gets K*10 inner steps.

MLP-specific properties
-----------------------
- Input u_s: (B, nt, nx, 1) — field only, no grid concat.
- MlpAdapter wraps the raw FourierMlp with a fixed query coordinate grid and
  vmaps it over all (t, x) points ([t, x, u] per point). Being pointwise, the
  MLP is resolution-invariant, so the two phases share the same weights (two
  MlpAdapters built once from the phase-1 / phase-2 time grids).
- Coordinates are fed NORMALISED to [0,1]^2: t/t_interval and (x-x0)/L → x/L
  (periodic offset drops out). The same t normalisation constant (t_interval)
  is used for both phases so the shared weights see physically-consistent
  coordinates. The KdV residual still uses the physical T and L.
- Two-phase curriculum, optimizer reset and causal loss follow the framework.
  Phase 2 uses the CViT-style temporal mask (protects the already-learned
  phase-1 head, gradually unfreezes it) on both the noise injection and the
  u1 update. The mask is computed for all modes, so sd_no_noise also works.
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
from src import FourierMlp, MlpAdapter, exp_sigma_schedule, create_train_state
from kdv import pde


def train(config, pde_data, mode='sd'):
    """
    Two-phase KdV Fourier-MLP training.

    Args:
        config   : ml_collections.ConfigDict  (from kdv/configs/mlp.py)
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

    # ── Normalised coordinate arrays for MlpAdapter ─────────────────────────
    # t normalised by t_interval (same constant for both phases), x by L.
    t_p1_norm = jnp.linspace(0.0, config.T_phase1, config.nt_phase1) / config.t_interval
    t_p2_norm = jnp.linspace(0.0, config.t_interval, config.nt) / config.t_interval
    x_norm    = jnp.arange(config.nx) / config.nx   # = (L*arange/nx) / L, in [0,1)

    # ── MLP model + per-phase adapters (shared params) ───────────────────────
    mlp     = FourierMlp(**config.model)
    model_c = MlpAdapter(mlp, t_p1_norm, x_norm)   # phase 1
    model_f = MlpAdapter(mlp, t_p2_norm, x_norm)   # phase 2

    # ── Model initialisation ─────────────────────────────────────────────────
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

        # Phase-2 temporal curriculum mask (CViT-style): protect the already-
        # learned phase-1 head early on, gradually unfreeze it as phase 2
        # progresses. Shape (1, nt, 1, 1). Computed for all modes so the u1
        # update below is always well-defined (also makes sd_no_noise work).
        sigma_progress = n / max(config.T_sigmas - 1, 1)
        p1_weight = jnp.clip((sigma_progress - 0.05) / 0.3, 0.0, 1.0)
        t_idx = jnp.arange(config.nt).astype(u1.dtype)
        tail_part = 1.0 / (1.0 + jnp.exp(-(t_idx - config.nt_phase1) / 3.0))
        mask = (tail_part + (1.0 - tail_part) * p1_weight)[None, :, None, None]

        if mode == 'sd':
            if sigma > 0:
                noise = grf_p2.sample(subkey, 1)[..., None]
                u_field = u1 + noise * sigma * mask   # noise scaled by the temporal mask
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

        # u1 update (phase-2 temporal mask, CViT-style — protects the head)
        if mode != 'baseline':
            u1_delta = state.apply_fn(state.params, u_s)
            u1 = u1 + u1_delta * mask

    run.finish()
    return np.array(u_pred), loss_log, error_log
