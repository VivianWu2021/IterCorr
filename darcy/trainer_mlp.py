"""
Darcy training loop (Fourier MLP) — sd / sd_no_noise / baseline.

MLP-specific properties:
- Input u_s: (B, H, W, 1) — field only, NO grid channels appended.
- MlpAdapter wraps raw FourierMlp with a fixed query coordinate grid and
  vmaps it over all grid points ([x, y, u] per point).
- Adapter built once inside train() from config coordinate spec.
- u_s = u_field (no grid concat).
"""

import time
import jax
import jax.numpy as jnp
from jax import random
import numpy as np
import wandb

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import MlpAdapter, exp_sigma_schedule, create_train_state
from darcy import pde


def train(config, model, pde_data, mode='sd', timing=None):
    """
    Args:
        config   : ml_collections.ConfigDict (from darcy/configs/mlp.py)
        model    : instantiated FourierMlp (raw; MlpAdapter built here)
        pde_data : dict returned by pde.setup(config)
        mode     : 'sd' | 'sd_no_noise' | 'baseline'
        timing   : optional dict, filled in place with wall-clock seconds:
                   compile (JIT warm-up, excluded from loop), loop (whole
                   training loop), step (train steps only), eval (test +
                   logging), outer (noise / u_s build / u1 update),
                   ms_per_step = 1e3 * step / (T * K)

    Returns:
        u_pred, loss_log, error_log
    """
    key = random.PRNGKey(config.seed)

    # Build MlpAdapter with [0,1]×[0,1] query grid (Dirichlet: endpoint=True)
    d0, d1 = config.mlp_dim0, config.mlp_dim1
    xs = jnp.linspace(d0.start, d0.end, d0.n, endpoint=d0.endpoint)
    ys = jnp.linspace(d1.start, d1.end, d1.n, endpoint=d1.endpoint)
    adapter = MlpAdapter(model, xs=xs, ys=ys)

    state, _ = create_train_state(
        random.PRNGKey(config.seed), adapter, config,
        jnp.ones(config.x_dim, dtype=jnp.float32))

    sigmas = exp_sigma_schedule(config.T,
                                sigma_min=config.sigma_min,
                                sigma_max=config.sigma_max)

    a      = pde_data['a']
    f      = pde_data['f']
    u_gt   = pde_data['u_gt']
    u_mask = pde_data['u_mask']
    grf    = pde_data['grf']
    u1     = pde_data['u1']
    lambda_u = config.lambda_u

    run = wandb.init(project=config.wandb.project, name=config.wandb.name)

    loss_log, error_log = [], []
    u_pred = None

    apply_jit = jax.jit(state.apply_fn)   # outer u1 update; same numerics

    # ---- JIT warm-up: outputs discarded, state / RNG untouched -> same trajectory
    u_s0 = u1
    t0 = time.perf_counter()
    if mode == 'baseline':
        jax.block_until_ready(pde._train_step_baseline(state, u_s0, a, f, u_mask))
        jax.block_until_ready(pde._test_baseline(state, u_s0, u_gt, a, f, u_mask))
    else:
        jax.block_until_ready(pde._train_step_sd(state, u_s0, u1, a, f, u_mask, lambda_u))
        jax.block_until_ready(pde._test_sd(state, u_s0, u1, u_gt, a, f, u_mask))
        jax.block_until_ready(apply_jit(state.params, u_s0))
    t_compile = time.perf_counter() - t0

    t_step = t_eval = t_outer = 0.0
    t_loop0 = time.perf_counter()

    for n, sigma in enumerate(sigmas):
        t0 = time.perf_counter()
        sigma = float(sigma)
        key, subkey = random.split(key)

        if mode == 'sd':
            if sigma > 0:
                noise   = 1e-2 * grf.sample(subkey, 1)[..., None]
                u_field = (u1 + noise * sigma).astype(u1.dtype)   # Darcy: all float32
            else:
                u_field = u1
        elif mode == 'sd_no_noise':
            u_field = u1
        else:  # baseline
            if n == 0:
                u_field = u1

        u_s = u_field  # MLP: field only, no grid concat

        jax.block_until_ready(u_s)
        t_outer += time.perf_counter() - t0

        t0 = time.perf_counter()      # start of current train-step segment
        start = t0                    # start of current 200-step print interval
        for k in range(config.K):
            if mode == 'baseline':
                state, loss = pde._train_step_baseline(state, u_s, a, f, u_mask)
            else:
                state, loss = pde._train_step_sd(state, u_s, u1, a, f, u_mask, lambda_u)

            if k % 200 == 0:
                jax.block_until_ready(state)
                te = time.perf_counter()
                t_step += te - t0
                if mode == 'baseline':
                    error, u_pred, loss_res = pde._test_baseline(
                        state, u_s, u_gt, a, f, u_mask)
                else:
                    error, u_pred, loss_res = pde._test_sd(
                        state, u_s, u1, u_gt, a, f, u_mask)

                loss_log.append(float(loss))
                error_log.append(float(error))
                run.log({'train_loss': float(loss), 'test_error': float(error),
                         'loss_res': float(loss_res)},
                        step=n * config.K + k)

                elapsed = te - start          # train steps only, excl. eval
                print(f'step {n * config.K + k:6d}  sigma {sigma:.2e}  '
                      f'loss {loss:.3e}  error {error:.3e}  time {elapsed:.2f}s')
                t0 = time.perf_counter()
                t_eval += t0 - te
                start = t0

        jax.block_until_ready(state)
        t_step += time.perf_counter() - t0

        t0 = time.perf_counter()
        if mode != 'baseline':
            delta = apply_jit(state.params, u_s)
            u1 = u1 + delta
            jax.block_until_ready(u1)
        t_outer += time.perf_counter() - t0

    t_loop = time.perf_counter() - t_loop0

    run.finish()

    if timing is not None:
        timing.update(compile=t_compile, loop=t_loop, step=t_step,
                      eval=t_eval, outer=t_outer,
                      ms_per_step=1e3 * t_step / (config.T * config.K))
    return np.array(u_pred) if u_pred is not None else None, loss_log, error_log
