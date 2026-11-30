"""
Poisson training loop (SD-PINN).

No time-window training, no curriculum, no ScalePINN — just the
self-diffusion sigma loop over a single fixed domain.
"""

import time
import jax
import jax.numpy as jnp
from jax import random
import numpy as np
import wandb

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import exp_sigma_schedule, create_train_state
from poisson import pde


def train(config, model, pde_data, training_type, timing=None):
    """
    Run Poisson SD-PINN training.

    Args:
        config        : ml_collections.ConfigDict
        model         : instantiated model (FNO2d, FourierUNet, CVitAdapter or MlpAdapter)
        pde_data      : dict returned by pde.setup(config)
        training_type : 'sd' | 'sd_no_noise' | 'baseline'
        timing        : optional dict, filled in place with wall-clock seconds:
                        compile (JIT warm-up, excluded from loop), loop (whole
                        training loop), step (train steps only), eval (test_fn +
                        logging), outer (noise / u_s build / u1 update),
                        ms_per_step = 1e3 * step / (T * K)

    Returns:
        u_pred    : (nx, ny) numpy array — prediction at the last logged step
        loss_log  : list of floats
        error_log : list of floats
    """
    use_grid_coords = getattr(config, 'use_grid_coords', True)

    sigmas = exp_sigma_schedule(config.T,
                                sigma_min=config.sigma_min,
                                sigma_max=config.sigma_max)

    key = random.PRNGKey(config.seed)

    run = wandb.init(project=config.wandb.project, name=config.wandb.name)

    state, _ = create_train_state(
        random.PRNGKey(config.seed),
        model,
        config,
        jnp.ones(config.x_dim, dtype=jnp.float32),
    )

    lambda_u = getattr(config, 'lambda_u', 1e-2)
    train_step, test_fn, _ = pde.make_train_fns(pde_data, training_type, lambda_u=lambda_u)

    u_gt = pde_data['u_gt']
    grids = pde_data['grids']
    grf = pde_data['grf']
    u1 = pde_data['u1']

    loss_log, error_log = [], []
    u_pred = None
    u_field = None

    apply_jit = jax.jit(model.apply)   # outer u1 update; numerically same as model.apply

    # ---- JIT warm-up: outputs discarded, state / RNG untouched -> same trajectory
    u_s0 = jnp.concatenate([u1, grids], axis=-1) if use_grid_coords else u1
    t0 = time.perf_counter()
    jax.block_until_ready(train_step(state, u_s0, u1, {}))
    jax.block_until_ready(test_fn(state, u_s0, u1, u_gt))
    if training_type in ('sd', 'sd_no_noise'):
        jax.block_until_ready(apply_jit(state.params, u_s0))
    t_compile = time.perf_counter() - t0

    t_step = t_eval = t_outer = 0.0
    t_loop0 = time.perf_counter()

    for n, sigma in enumerate(sigmas):
        t0 = time.perf_counter()
        sigma = float(sigma)

        if training_type == 'sd':
            key, subkey = random.split(key)
            noise = grf.sample(subkey, 1)[..., None]
            u_field = u1 + noise * sigma
        elif training_type == 'sd_no_noise':
            u_field = u1
        else:  # baseline — fixed input throughout
            if n == 0:
                u_field = u1

        if use_grid_coords:
            u_s = jnp.concatenate([u_field, grids], axis=-1)
        else:
            u_s = u_field
        jax.block_until_ready(u_s)
        t_outer += time.perf_counter() - t0

        t0 = time.perf_counter()      # start of current train-step segment
        start = t0                    # start of current 200-step print interval
        for k in range(config.K):
            state, loss, _ = train_step(state, u_s, u1, {})

            if k % 200 == 0:
                jax.block_until_ready(state)
                te = time.perf_counter()
                t_step += te - t0
                elapsed = te - start
                error, u_pred, metrics = test_fn(state, u_s, u1, u_gt)

                loss_log.append(float(loss))
                error_log.append(float(error))

                run.log({'train_loss': loss, 'test_error': error, **metrics},
                        step=n * config.K + k)

                print(f"step: {n * config.K + k:6d}  "
                      f"sigma: {sigma:.2e}  "
                      f"loss: {loss:.3e}  error: {error:.3e}  "
                      f"time: {elapsed:.2f}s")
                t0 = time.perf_counter()
                t_eval += t0 - te
                start = t0

        jax.block_until_ready(state)
        t_step += time.perf_counter() - t0

        t0 = time.perf_counter()
        if training_type in ('sd', 'sd_no_noise'):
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
