"""
Darcy flow equation on [0,1]^2 with zero Dirichlet BC.

    PDE:  -div(a(x,y) · grad u) = f(x,y)

Boundary condition: u = 0 on ∂Ω (enforced via u_mask = sin(πx)sin(πy)).
Forcing term: f = 1 (constant).
Coefficient field: a(x,y) loaded from data.
"""

import numpy as np
import jax
import jax.numpy as jnp
from jax import jit
from functools import partial

from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import GaussianRandomField


# ---------------------------------------------------------------------------
# FD solver (numpy / scipy — called once in setup, not JIT-compiled)
# ---------------------------------------------------------------------------

def solve_darcy(a, f_val=1.0):
    """
    Solve -div(a grad u) = f_val on (0,1)^2 with u=0 on boundary.
    5-point finite-difference stencil on a uniform grid.

    Args:
        a     : (N, N) numpy array of coefficients
        f_val : scalar RHS value (default 1.0)

    Returns:
        u_full : (N, N) float64 solution (boundary = 0)
    """
    a = np.asarray(a, dtype=np.float64)
    N = a.shape[0]
    h = 1.0 / (N - 1)
    n_int = (N - 2) ** 2

    A = lil_matrix((n_int, n_int), dtype=np.float64)
    b = np.full(n_int, f_val * h * h, dtype=np.float64)

    def idx(i, j):
        return (i - 1) * (N - 2) + (j - 1)

    for i in range(1, N - 1):
        for j in range(1, N - 1):
            k = idx(i, j)
            aE = 0.5 * (a[i, j] + a[i, j + 1])
            aW = 0.5 * (a[i, j] + a[i, j - 1])
            aN = 0.5 * (a[i, j] + a[i - 1, j])
            aD = 0.5 * (a[i, j] + a[i + 1, j])
            A[k, k] = aE + aW + aN + aD
            if j + 1 <= N - 2:
                A[k, idx(i, j + 1)] = -aE
            if j - 1 >= 1:
                A[k, idx(i, j - 1)] = -aW
            if i - 1 >= 1:
                A[k, idx(i - 1, j)] = -aN
            if i + 1 <= N - 2:
                A[k, idx(i + 1, j)] = -aD

    u_int = spsolve(A.tocsr(), b)
    u_full = np.zeros((N, N), dtype=np.float64)
    u_full[1:-1, 1:-1] = u_int.reshape((N - 2, N - 2))
    return u_full


# ---------------------------------------------------------------------------
# PDE residual (JIT-compatible, called inside loss functions)
# ---------------------------------------------------------------------------

def darcy_operator(u, a, f):
    """
    Compute -div(a grad u) - f at interior points using FD stencil.

    Args:
        u, a, f : (n, n) JAX arrays

    Returns:
        res : (n-2, n-2) residual at interior grid points
    """
    n = u.shape[0]
    h = 1.0 / (n - 1)

    uc = u[1:-1, 1:-1]
    uE = u[2:,   1:-1]
    uW = u[:-2,  1:-1]
    uN = u[1:-1, 2:]
    uS = u[1:-1, :-2]

    ac = a[1:-1, 1:-1]
    aE = 0.5 * (ac + a[2:,   1:-1])
    aW = 0.5 * (ac + a[:-2,  1:-1])
    aN = 0.5 * (ac + a[1:-1, 2:])
    aS = 0.5 * (ac + a[1:-1, :-2])

    div = (aE * (uE - uc) - aW * (uc - uW)
         + aN * (uN - uc) - aS * (uc - uS)) / (h * h)

    return -div - f[1:-1, 1:-1]


# ---------------------------------------------------------------------------
# BC mask: sin(πx)sin(πy) ensures u=0 on ∂[0,1]^2
# ---------------------------------------------------------------------------

def make_mask(nx, ny):
    """Return (nx, ny) float32 BC mask sin(πx)sin(πy)."""
    x = jnp.linspace(0.0, 1.0, nx)[:, None]
    y = jnp.linspace(0.0, 1.0, ny)[None, :]
    return (jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)).astype(jnp.float32)


# ---------------------------------------------------------------------------
# JIT loss functions — SD / SD-no-noise  (u_pred = u_mask * (u1 + delta))
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(0, 7))
def _loss_sd(apply_fn, params, u_s, u1, a, f, u_mask, lambda_u):
    delta = apply_fn(params, u_s)
    u_pred = u_mask * (u1 + delta)[0, :, :, 0]
    loss_res = jnp.mean(darcy_operator(u_pred, a, f) ** 2)
    loss_u   = jnp.mean(delta ** 2)
    return loss_res + lambda_u * loss_u


# ---------------------------------------------------------------------------
# JIT loss functions — Baseline  (u_pred = u_mask * model_out, no loss_u)
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(0,))
def _loss_baseline(apply_fn, params, u_s, a, f, u_mask):
    u_pred = u_mask * apply_fn(params, u_s)[0, :, :, 0]
    return jnp.mean(darcy_operator(u_pred, a, f) ** 2)


# ---------------------------------------------------------------------------
# JIT train steps
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(6,))
def _train_step_sd(state, u_s, u1, a, f, u_mask, lambda_u):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_sd(state.apply_fn, p, u_s, u1, a, f, u_mask, lambda_u)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


@jit
def _train_step_baseline(state, u_s, a, f, u_mask):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_baseline(state.apply_fn, p, u_s, a, f, u_mask)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


# ---------------------------------------------------------------------------
# JIT test functions
# ---------------------------------------------------------------------------

@jit
def _test_sd(state, u_s, u1, u_gt, a, f, u_mask):
    delta  = state.apply_fn(state.params, u_s)
    u_pred = u_mask * (u1 + delta)[0, :, :, 0]
    error    = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    loss_res = jnp.mean(darcy_operator(u_pred, a, f) ** 2)
    return error, u_pred, loss_res


@jit
def _test_baseline(state, u_s, u_gt, a, f, u_mask):
    u_pred = u_mask * state.apply_fn(state.params, u_s)[0, :, :, 0]
    error    = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    loss_res = jnp.mean(darcy_operator(u_pred, a, f) ** 2)
    return error, u_pred, loss_res


# ---------------------------------------------------------------------------
# Setup (call once before training)
# ---------------------------------------------------------------------------

def setup(config):
    """
    Load data, build ground truth, GRF, grids, BC mask, and initial u1.

    Returns a dict with keys:
        a        : (nx, ny) jax float32 — coefficient field
        f        : (nx, ny) jax float32 — forcing term (ones)
        u_gt     : (nx, ny) jax float32 — FD ground truth
        u_mask   : (nx, ny) jax float32 — sin(πx)sin(πy) BC mask
        grids    : (1, nx, ny, 2) jax float32 — coordinate channels
        grf      : GaussianRandomField instance
        u1       : (1, nx, ny, 1) jax float32 — initial reference field
    """
    import torch

    nx, ny = config.nx, config.ny

    # Load coefficient field from data file
    data   = torch.load(config.data_path, map_location='cpu')
    a_np   = data['F_train'].numpy()[0, :, :, 0]
    a_jax  = jax.image.resize(jnp.array(a_np), (nx, ny), method='nearest')
    a      = jnp.array(a_jax, dtype=jnp.float32)

    # Solve for ground truth (numpy / scipy)
    u_gt = jnp.array(solve_darcy(np.array(a_jax), f_val=1.0), dtype=jnp.float32)

    # Forcing and BC mask
    f      = jnp.ones((nx, ny), dtype=jnp.float32)
    u_mask = make_mask(nx, ny)

    # Coordinate grids for FNO / UNet (concatenated as input channels)
    XX, YY = jnp.meshgrid(jnp.linspace(0.0, 1.0, nx),
                           jnp.linspace(0.0, 1.0, ny), indexing='ij')
    grids = jnp.stack([XX, YY], axis=-1)[None, ...].astype(jnp.float32)

    # GRF for noise injection
    grf_u1 = GaussianRandomField(size=(nx, ny), alpha =10.0, tau=10.0, sigma=1.0)
    grf = GaussianRandomField(size=(nx, ny), alpha =2.0, tau=7.0)

    # Initial u1 (GRF sample)
    key = jax.random.PRNGKey(config.seed)
    u1  = jnp.array(grf_u1.sample(key, 1)[..., None], dtype=jnp.float32)

    return dict(a=a, f=f, u_gt=u_gt, u_mask=u_mask,
                grids=grids, grf=grf, u1=u1)
