"""
Poisson equation on [0,1]^2 with periodic boundary conditions.

    PDE:   -Δu = f,   u periodic,  mean(u) = 0

Exact solution used for testing:
    u(x,y) = sin(4πx)sin(2πy) + sin(16πx)sin(64πy) / 16
    f(x,y) = 20π² sin(4πx)sin(2πy) + 272π² sin(16πx)sin(64πy)

Training modes
--------------
sd          : self-diffusion; GRF noise injected into u_s, u1 updated after each sigma step
sd_no_noise : self-diffusion without noise (u_s built from u1 only)
baseline    : standard PINN (fixed input, direct prediction)
"""

import jax
import jax.numpy as jnp
from jax import jit
from functools import partial

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import GaussianRandomField


# ---------------------------------------------------------------------------
# PDE operator
# ---------------------------------------------------------------------------

def poisson_residual(u, f, Lx=1.0, Ly=1.0):
    """
    Spectral Poisson residual  r = -Δu - f.

    Args:
        u : (nx, ny) float array — predicted solution
        f : (nx, ny) float array — right-hand side
    Returns:
        r : (nx, ny) float32
    """
    u = jnp.asarray(u, dtype=jnp.float64)
    f = jnp.asarray(f, dtype=jnp.float64)
    nx, ny = u.shape

    kx = 2 * jnp.pi * jnp.fft.fftfreq(nx, d=Lx / nx)
    ky = 2 * jnp.pi * jnp.fft.fftfreq(ny, d=Ly / ny)
    KX, KY = jnp.meshgrid(kx, ky, indexing='ij')

    u_hat = jnp.fft.fft2(u)
    delta_u = jnp.fft.ifft2(-(KX ** 2 + KY ** 2) * u_hat).real
    return (-delta_u - f).astype(jnp.float32)


# ---------------------------------------------------------------------------
# Exact solution & RHS
# ---------------------------------------------------------------------------

def f_rhs(x, y):
    return (20 * jnp.pi ** 2 * jnp.sin(4.0 * jnp.pi * x) * jnp.sin(2.0 * jnp.pi * y) +
            272 * jnp.pi ** 2 * jnp.sin(16.0 * jnp.pi * x) * jnp.sin(64.0 * jnp.pi * y))


def u_exact(x, y):
    return (jnp.sin(4.0 * jnp.pi * x) * jnp.sin(2.0 * jnp.pi * y) +
            jnp.sin(16.0 * jnp.pi * x) * jnp.sin(64.0 * jnp.pi * y) / 16.0)


# ---------------------------------------------------------------------------
# Setup  (call once before training)
# ---------------------------------------------------------------------------

def setup(config):
    """
    Build all PDE-specific data needed for training.

    Returns a dict with keys: f, u_gt, grids, u1, grf
    """
    nx, ny = config.nx, config.ny

    x = jnp.linspace(0, 1, nx, endpoint=False)[:, None]
    y = jnp.linspace(0, 1, ny, endpoint=False)[None, :]

    XX, YY = jnp.meshgrid(
        jnp.linspace(0, 1, nx, endpoint=False),
        jnp.linspace(0, 1, ny, endpoint=False),
        indexing='ij',
    )
    grids = jnp.stack([XX, YY], axis=-1)[None, ...]   # (1, nx, ny, 2)

    u1 = (jnp.sin(2.0 * jnp.pi * x) * jnp.sin(2.0 * jnp.pi * y))[None, :, :, None]

    return dict(
        f=f_rhs(x, y),          # (nx, ny)
        u_gt=u_exact(x, y),     # (nx, ny)
        grids=grids,             # (1, nx, ny, 2)
        u1=u1,                   # (1, nx, ny, 1)
        grf=GaussianRandomField(size=(nx, ny), alpha=2.0, tau=7.0, sigma=None),
    )


# ---------------------------------------------------------------------------
# JIT-compiled loss / train-step / test functions
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(0, 5))
def _loss_sd(apply_fn, params, u_s, u1, f, lambda_u=1e-2):
    """Loss for sd / sd_no_noise: PDE residual + lambda_u * ||delta||^2."""
    delta = apply_fn(params, u_s)
    u_pred = (u1 + delta)[0, :, :, 0]
    u_pred = u_pred - jnp.mean(u_pred)
    loss_res = jnp.mean(poisson_residual(u_pred, f) ** 2)
    loss_u = jnp.mean(delta ** 2)
    return loss_res + lambda_u * loss_u


@partial(jit, static_argnums=(0,))
def _loss_baseline(apply_fn, params, u_s, f):
    """Loss for baseline: PDE residual only, direct prediction."""
    u_pred = apply_fn(params, u_s)[0, :, :, 0]
    u_pred = u_pred - jnp.mean(u_pred)
    return jnp.mean(poisson_residual(u_pred, f) ** 2)


@partial(jit, static_argnums=(4,))
def _train_step_sd(state, u_s, u1, f, lambda_u=1e-2):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_sd(state.apply_fn, p, u_s, u1, f, lambda_u)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


@jit
def _train_step_baseline(state, u_s, f):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_baseline(state.apply_fn, p, u_s, f)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


@jit
def _test_sd(state, u_s, u1, u_gt, f):
    delta = state.apply_fn(state.params, u_s)
    u_pred = (u1 + delta)[0, :, :, 0]
    u_pred = u_pred - jnp.mean(u_pred)
    error = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    return error, u_pred, {
        'loss_res': jnp.mean(poisson_residual(u_pred, f) ** 2),
        'loss_u': jnp.mean(delta ** 2),
    }


@jit
def _test_baseline(state, u_s, u_gt, f):
    u_pred = state.apply_fn(state.params, u_s)[0, :, :, 0]
    u_pred = u_pred - jnp.mean(u_pred)
    error = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    return error, u_pred, {
        'loss_res': jnp.mean(poisson_residual(u_pred, f) ** 2),
        'loss_u': jnp.array(0.0),
    }


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def make_train_fns(pde_data, training_type, lambda_u=1e-2):
    """
    Return (train_step, test_fn, init_aux_fn) with unified signatures:

        train_step(state, u_s, u1, aux) -> (state, loss, aux_new)
        test_fn(state, u_s, u1, u_gt)   -> (error, u_pred, metrics_dict)
        init_aux_fn                      : None  (Poisson needs no auxiliary state)

    Args:
        pde_data      : dict returned by setup()
        training_type : 'sd' | 'sd_no_noise' | 'baseline'
        lambda_u      : weight for ||delta||^2 regulariser (set per backbone via config.lambda_u)
    """
    f = pde_data['f']

    if training_type in ('sd', 'sd_no_noise'):
        def train_step(state, u_s, u1, aux):
            state, loss = _train_step_sd(state, u_s, u1, f, lambda_u)
            return state, loss, {}

        def test_fn(state, u_s, u1, u_gt):
            return _test_sd(state, u_s, u1, u_gt, f)

    elif training_type == 'baseline':
        def train_step(state, u_s, u1, aux):
            state, loss = _train_step_baseline(state, u_s, f)
            return state, loss, {}

        def test_fn(state, u_s, u1, u_gt):
            return _test_baseline(state, u_s, u_gt, f)

    else:
        raise ValueError(f"Unknown training_type: {training_type!r}. "
                         "Choose from 'sd', 'sd_no_noise', 'baseline'.")

    return train_step, test_fn, None
