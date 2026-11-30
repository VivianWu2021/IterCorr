"""
KdV equation: u_t + eta*u*u_x + mu^2*u_xxx = 0
Domain: x in [-1, 1] periodic, t in [0, T]
IC: u(x, 0) = cos(pi*x)

Spatial derivatives: dealiased pseudo-spectral.
Time derivative: 4th-order central FD at interior, 1st-order at boundaries.
Residual shape: (nt-1, nx).

UNet padding constants (UNet requires nt divisible by 2^n_downsamples=4):
    PAD_NT_P1 = 128   (next multiple of 4 >= 126)
    PAD_NT_P2 = 256   (next multiple of 4 >= 251)
"""

import numpy as np
import jax
import jax.numpy as jnp
import jax.lax as lax
from jax import jit
from functools import partial

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import GaussianRandomField


# ---------------------------------------------------------------------------
# Ground-truth solver: ETDRK4 pseudo-spectral
# ---------------------------------------------------------------------------

def generate_kdv_gt(u0, T, nt, nx, L=2.0, eta=1.0, mu=0.022,
                    dt=1e-5, dealias=True, return_grid=False):
    """
    ETDRK4 pseudo-spectral solver for KdV.

    Args:
        u0  : (nx,) initial condition on x in [x0, x1)
        T   : time duration
        nt  : number of output time steps (including t=0)
        nx  : number of spatial points
        L   : domain length (e.g. 2.0 for x in [-1, 1])
    Returns:
        u_out : (nt, nx) float64, and optionally t_out, x_out
    """
    u0 = np.asarray(u0, dtype=np.float64)
    x = (L * np.arange(nx) / nx).astype(np.float64)

    k = 2 * np.pi * np.fft.fftfreq(nx, d=L / nx)
    ik = 1j * k
    Lhat = mu**2 * (ik * k**2)  # linear operator in Fourier space

    mask = (np.abs(k) < (2/3) * np.max(np.abs(k))).astype(np.float64) if dealias else 1.0

    def nonlinear(uhat):
        u = np.fft.ifft(uhat).real
        ux = np.fft.ifft(ik * uhat).real
        return mask * np.fft.fft(-eta * u * ux)

    nsteps = int(np.round(T / dt))
    dt_eff = T / nsteps

    E = np.exp(dt_eff * Lhat)
    E2 = np.exp(dt_eff * Lhat / 2)
    M = 32
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = dt_eff * Lhat[:, None] + r[None, :]

    Q  = dt_eff * np.mean((np.exp(LR / 2) - 1) / LR, axis=1)
    f1 = dt_eff * np.mean((-4 - LR + np.exp(LR) * (4 - 3*LR + LR**2)) / LR**3, axis=1)
    f2 = dt_eff * np.mean((2 + LR + np.exp(LR) * (LR - 2)) / LR**3, axis=1)
    f3 = dt_eff * np.mean((-4 - 3*LR - LR**2 + np.exp(LR) * (4 - LR)) / LR**3, axis=1)

    uhat = np.fft.fft(u0)
    u_out = np.zeros((nt, nx), dtype=np.float64)
    save_steps = np.linspace(0, nsteps, nt, endpoint=True).round().astype(int)
    u_out[0] = u0
    curr = 1

    for step in range(1, nsteps + 1):
        Nv = nonlinear(uhat)
        a  = E2 * uhat + Q * Nv
        Na = nonlinear(a)
        b  = E2 * uhat + Q * Na
        Nb = nonlinear(b)
        c  = E2 * a    + Q * (2 * Nb - Nv)
        Nc = nonlinear(c)
        uhat = E * uhat + f1 * Nv + 2 * f2 * (Na + Nb) + f3 * Nc
        if curr < nt and step == save_steps[curr]:
            u_out[curr] = np.fft.ifft(uhat).real
            curr += 1

    if return_grid:
        t_out = np.linspace(0, T, nt)
        return u_out, t_out, x
    return u_out


# ---------------------------------------------------------------------------
# KdV residual operator
# ---------------------------------------------------------------------------

def kdv_operator_spectral_implicit(u, eta, mu, T, L):
    """
    KdV residual with 4th-order FD in time and dealiased spectral in space.

    Returns (nt-1, nx) float32:
      rows 0,1   : 1st-order FD at t=0,1
      rows 2..nt-3 : 4th-order central FD
      row  nt-2  : 1st-order FD at t=nt-1
    """
    u = jnp.asarray(u, dtype=jnp.float64)
    nt, nx = u.shape
    dt = T / (nt - 1)
    dx = L / nx

    k = 2 * jnp.pi * jnp.fft.fftfreq(nx, d=dx)
    ik = 1j * k
    ik3 = -1j * k**3
    dealias = (jnp.abs(k) < (2/3) * (jnp.pi / dx)).astype(jnp.float64)

    uhat = jnp.fft.fft(u, axis=1) * dealias[None, :]
    u_d  = jnp.fft.ifft(uhat, axis=1).real
    ux   = jnp.fft.ifft(ik[None, :]  * uhat, axis=1).real
    ux3  = jnp.fft.ifft(ik3[None, :] * uhat, axis=1).real

    nonlin_hat = jnp.fft.fft(eta * u_d * ux, axis=1) * dealias[None, :]
    nonlin     = jnp.fft.ifft(nonlin_hat, axis=1).real
    res_spatial = nonlin + mu**2 * ux3  # (nt, nx)

    # 4th-order central FD at interior (rows 2..nt-3)
    u_t   = (-u[4:] + 8*u[3:-1] - 8*u[1:-3] + u[:-4]) / (12 * dt)  # (nt-4, nx)
    right = res_spatial[2:-2]                                          # (nt-4, nx)
    res_interior = u_t + right

    # 1st-order FD at boundaries
    r_0    = (u[1]  - u[0])  / dt + (res_spatial[0]  + res_spatial[1])  * 0.5
    r_1    = (u[2]  - u[1])  / dt + (res_spatial[1]  + res_spatial[2])  * 0.5
    r_last = (u[-1] - u[-2]) / dt + (res_spatial[-2] + res_spatial[-1]) * 0.5

    res = jnp.concatenate(
        [r_0[None, :], r_1[None, :], res_interior, r_last[None, :]], axis=0
    )
    return res.astype(jnp.float32)  # (nt-1, nx)


# ---------------------------------------------------------------------------
# JIT loss functions
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(0, 10))
def _loss_sd(apply_fn, params, u_s, u1, u_ic, eta, mu, T, L,
             tol, num_group, lambda_ic, lambda_u):
    u      = apply_fn(params, u_s)
    u_pred = (u + u1)[0, :, :, 0]

    res    = kdv_operator_spectral_implicit(u_pred, eta, mu, T, L)
    res_sq = jnp.mean(res**2, axis=-1)                        # (nt-1,)
    res_g  = res_sq.reshape(num_group, -1).mean(axis=1)       # (num_group,)
    M_tri  = jnp.triu(jnp.ones((num_group, num_group)), k=1).T
    W      = lax.stop_gradient(jnp.exp(-tol * (M_tri @ res_g)))
    loss_res = jnp.mean(W * res_g)

    loss_ic = jnp.mean((u_pred[0, :] - u_ic)**2)
    loss_u  = jnp.mean(u**2)
    return loss_res + lambda_ic * loss_ic + lambda_u * loss_u


@partial(jit, static_argnums=(0, 9))
def _loss_baseline(apply_fn, params, u_s, u_ic, eta, mu, T, L,
                   tol, num_group, lambda_ic):
    u_pred = apply_fn(params, u_s)[0, :, :, 0]

    res    = kdv_operator_spectral_implicit(u_pred, eta, mu, T, L)
    res_sq = jnp.mean(res**2, axis=-1)
    res_g  = res_sq.reshape(num_group, -1).mean(axis=1)
    M_tri  = jnp.triu(jnp.ones((num_group, num_group)), k=1).T
    W      = lax.stop_gradient(jnp.exp(-tol * (M_tri @ res_g)))
    loss_res = jnp.mean(W * res_g)

    loss_ic = jnp.mean((u_pred[0, :] - u_ic)**2)
    return loss_res + lambda_ic * loss_ic


# ---------------------------------------------------------------------------
# JIT train steps
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(9,))
def _train_step_sd(state, u_s, u1, u_ic, eta, mu, T, L,
                   tol, num_group, lambda_ic, lambda_u):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_sd(state.apply_fn, p, u_s, u1, u_ic, eta, mu, T, L,
                           tol, num_group, lambda_ic, lambda_u)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


@partial(jit, static_argnums=(8,))
def _train_step_baseline(state, u_s, u_ic, eta, mu, T, L,
                         tol, num_group, lambda_ic):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_baseline(state.apply_fn, p, u_s, u_ic, eta, mu, T, L,
                                 tol, num_group, lambda_ic)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


# ---------------------------------------------------------------------------
# JIT test functions
# ---------------------------------------------------------------------------

@jit
def _test_sd(state, u_s, u1, u_gt, u_ic, eta, mu, T, L):
    u      = state.apply_fn(state.params, u_s)
    u_pred = (u + u1)[0, :, :, 0]
    error    = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    loss_res = jnp.mean(kdv_operator_spectral_implicit(u_pred, eta, mu, T, L)**2)
    loss_u   = jnp.mean(u**2)
    return error, u_pred, loss_res, loss_u


@jit
def _test_baseline(state, u_s, u_gt, u_ic, eta, mu, T, L):
    u_pred   = state.apply_fn(state.params, u_s)[0, :, :, 0]
    error    = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    loss_res = jnp.mean(kdv_operator_spectral_implicit(u_pred, eta, mu, T, L)**2)
    return error, u_pred, loss_res


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def setup(config):
    """
    Generate KdV GT for both phases and build GRFs and coordinate grids.

    Returns dict with keys:
        u_gt_p1  : (nt_phase1, nx) float32 — phase-1 ground truth
        u_gt_p2  : (nt,        nx) float32 — phase-2 ground truth
        u_ic     : (nx,) float32 — initial condition
        grids_p1 : (1, nt_phase1, nx, 2) — (t, x) grids for phase 1
        grids_p2 : (1, nt,        nx, 2) — (t, x) grids for phase 2
        grf_p1   : GaussianRandomField for phase 1
        grf_p2   : GaussianRandomField for phase 2
    """
    nx_gt  = 1024
    nt_gt  = 1001
    L      = config.x1 - config.x0

    x_ic0  = np.linspace(config.x0, config.x1, nx_gt, endpoint=False)
    u_ic0  = np.cos(np.pi * x_ic0)

    # ── Phase 1: [0, T_phase1] ──────────────────────────────────────────────
    T_p1  = config.T_phase1
    nt_p1 = config.nt_phase1
    nt_p1_gt = (nt_p1 - 1) * 4 + 1  # 501 for nt_p1=126

    u_raw_p1, t_p1, x_p1 = generate_kdv_gt(
        u_ic0, T=T_p1, nt=nt_p1_gt, nx=nx_gt,
        L=L, eta=config.eta, mu=config.mu, return_grid=True)
    u_gt_p1 = u_raw_p1[::4, ::4].astype(np.float32)  # (nt_p1, nx)
    t_p1_ds = t_p1[::4]
    x_p1_ds = x_p1[::4]

    TT_p1, XX_p1 = jnp.meshgrid(jnp.array(t_p1_ds), jnp.array(x_p1_ds), indexing='ij')
    grids_p1 = jnp.stack([TT_p1, XX_p1], axis=-1)[None, ...]  # (1, nt_p1, nx, 2)

    # ── Phase 2: [0, t_interval] ────────────────────────────────────────────
    u_raw_p2, t_p2, x_p2 = generate_kdv_gt(
        u_ic0, T=config.t_interval, nt=nt_gt, nx=nx_gt,
        L=L, eta=config.eta, mu=config.mu, return_grid=True)
    u_gt_p2 = u_raw_p2[::4, ::4].astype(np.float32)  # (nt, nx)
    t_p2_ds = t_p2[::4]
    x_p2_ds = x_p2[::4]

    TT_p2, XX_p2 = jnp.meshgrid(jnp.array(t_p2_ds), jnp.array(x_p2_ds), indexing='ij')
    grids_p2 = jnp.stack([TT_p2, XX_p2], axis=-1)[None, ...]  # (1, nt, nx, 2)

    u_ic = jnp.array(u_gt_p1[0], dtype=jnp.float32)

    grf_p1 = GaussianRandomField(size=(nt_p1, config.nx), alpha=6.0, tau=7.0) # higher alpha for smoother samples that match the smoothness of KdV solutions
    grf_p2 = GaussianRandomField(size=(config.nt, config.nx), alpha=2.0, tau=7.0)

    return dict(
        u_gt_p1=jnp.array(u_gt_p1),
        u_gt_p2=jnp.array(u_gt_p2),
        u_ic=u_ic,
        grids_p1=grids_p1,
        grids_p2=grids_p2,
        grf_p1=grf_p1,
        grf_p2=grf_p2,
    )


# ===========================================================================
# UNet-specific padding and JIT functions
# ch_mults=(1,2,4) → 2 downsamples → divisor=4
#   126 → pad to 128   (128 % 4 == 0)
#   251 → pad to 256   (256 % 4 == 0)
# ===========================================================================

PAD_NT_P1 = 128
PAD_NT_P2 = 256


# ---------------------------------------------------------------------------
# JIT loss functions — UNet, Phase 1 (nt=126, pad to 128)
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(0, 10))
def _loss_unet_p1_sd(apply_fn, params, u_s, u1, u_ic, eta, mu, T, L,
                     tol, num_group, lambda_ic, lambda_u):
    nt       = u_s.shape[1]
    u_s_pad  = jnp.pad(u_s, ((0, 0), (0, PAD_NT_P1 - nt), (0, 0), (0, 0)))
    unet_out = apply_fn(params, u_s_pad)[:, :nt, :, :]
    u_pred   = (unet_out + u1)[0, :, :, 0]

    res    = kdv_operator_spectral_implicit(u_pred, eta, mu, T, L)
    res_sq = jnp.mean(res**2, axis=-1)
    res_g  = res_sq.reshape(num_group, -1).mean(axis=1)
    M_tri  = jnp.triu(jnp.ones((num_group, num_group)), k=1).T
    W      = lax.stop_gradient(jnp.exp(-tol * (M_tri @ res_g)))
    loss_res = jnp.mean(W * res_g)

    loss_ic = jnp.mean((u_pred[0, :] - u_ic)**2)
    loss_u  = jnp.mean(unet_out**2)
    return loss_res + lambda_ic * loss_ic + lambda_u * loss_u


@partial(jit, static_argnums=(0, 9))
def _loss_unet_p1_baseline(apply_fn, params, u_s, u_ic, eta, mu, T, L,
                            tol, num_group, lambda_ic):
    nt      = u_s.shape[1]
    u_s_pad = jnp.pad(u_s, ((0, 0), (0, PAD_NT_P1 - nt), (0, 0), (0, 0)))
    u_pred  = apply_fn(params, u_s_pad)[0, :nt, :, 0]

    res    = kdv_operator_spectral_implicit(u_pred, eta, mu, T, L)
    res_sq = jnp.mean(res**2, axis=-1)
    res_g  = res_sq.reshape(num_group, -1).mean(axis=1)
    M_tri  = jnp.triu(jnp.ones((num_group, num_group)), k=1).T
    W      = lax.stop_gradient(jnp.exp(-tol * (M_tri @ res_g)))
    loss_res = jnp.mean(W * res_g)

    loss_ic = jnp.mean((u_pred[0, :] - u_ic)**2)
    return loss_res + lambda_ic * loss_ic


# ---------------------------------------------------------------------------
# JIT loss functions — UNet, Phase 2 (nt=251, pad to 256)
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(0, 10))
def _loss_unet_p2_sd(apply_fn, params, u_s, u1, u_ic, eta, mu, T, L,
                     tol, num_group, lambda_ic, lambda_u):
    nt       = u_s.shape[1]
    u_s_pad  = jnp.pad(u_s, ((0, 0), (0, PAD_NT_P2 - nt), (0, 0), (0, 0)))
    unet_out = apply_fn(params, u_s_pad)[:, :nt, :, :]
    u_pred   = (unet_out + u1)[0, :, :, 0]

    res    = kdv_operator_spectral_implicit(u_pred, eta, mu, T, L)
    res_sq = jnp.mean(res**2, axis=-1)
    res_g  = res_sq.reshape(num_group, -1).mean(axis=1)
    M_tri  = jnp.triu(jnp.ones((num_group, num_group)), k=1).T
    W      = lax.stop_gradient(jnp.exp(-tol * (M_tri @ res_g)))
    loss_res = jnp.mean(W * res_g)

    loss_ic = jnp.mean((u_pred[0, :] - u_ic)**2)
    loss_u  = jnp.mean(unet_out**2)
    return loss_res + lambda_ic * loss_ic + lambda_u * loss_u


@partial(jit, static_argnums=(0, 9))
def _loss_unet_p2_baseline(apply_fn, params, u_s, u_ic, eta, mu, T, L,
                            tol, num_group, lambda_ic):
    nt      = u_s.shape[1]
    u_s_pad = jnp.pad(u_s, ((0, 0), (0, PAD_NT_P2 - nt), (0, 0), (0, 0)))
    u_pred  = apply_fn(params, u_s_pad)[0, :nt, :, 0]

    res    = kdv_operator_spectral_implicit(u_pred, eta, mu, T, L)
    res_sq = jnp.mean(res**2, axis=-1)
    res_g  = res_sq.reshape(num_group, -1).mean(axis=1)
    M_tri  = jnp.triu(jnp.ones((num_group, num_group)), k=1).T
    W      = lax.stop_gradient(jnp.exp(-tol * (M_tri @ res_g)))
    loss_res = jnp.mean(W * res_g)

    loss_ic = jnp.mean((u_pred[0, :] - u_ic)**2)
    return loss_res + lambda_ic * loss_ic


# ---------------------------------------------------------------------------
# JIT train steps — UNet
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(9,))
def _train_step_unet_p1_sd(state, u_s, u1, u_ic, eta, mu, T, L,
                            tol, num_group, lambda_ic, lambda_u):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_unet_p1_sd(state.apply_fn, p, u_s, u1, u_ic, eta, mu, T, L,
                                    tol, num_group, lambda_ic, lambda_u)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


@partial(jit, static_argnums=(8,))
def _train_step_unet_p1_baseline(state, u_s, u_ic, eta, mu, T, L,
                                  tol, num_group, lambda_ic):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_unet_p1_baseline(state.apply_fn, p, u_s, u_ic, eta, mu, T, L,
                                          tol, num_group, lambda_ic)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


@partial(jit, static_argnums=(9,))
def _train_step_unet_p2_sd(state, u_s, u1, u_ic, eta, mu, T, L,
                            tol, num_group, lambda_ic, lambda_u):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_unet_p2_sd(state.apply_fn, p, u_s, u1, u_ic, eta, mu, T, L,
                                    tol, num_group, lambda_ic, lambda_u)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


@partial(jit, static_argnums=(8,))
def _train_step_unet_p2_baseline(state, u_s, u_ic, eta, mu, T, L,
                                  tol, num_group, lambda_ic):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_unet_p2_baseline(state.apply_fn, p, u_s, u_ic, eta, mu, T, L,
                                          tol, num_group, lambda_ic)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


# ---------------------------------------------------------------------------
# JIT test functions — UNet
# ---------------------------------------------------------------------------

@jit
def _test_unet_p1_sd(state, u_s, u1, u_gt, u_ic, eta, mu, T, L):
    nt       = u_s.shape[1]
    u_s_pad  = jnp.pad(u_s, ((0, 0), (0, PAD_NT_P1 - nt), (0, 0), (0, 0)))
    unet_out = state.apply_fn(state.params, u_s_pad)[:, :nt, :, :]
    u_pred   = (unet_out + u1)[0, :, :, 0]
    error    = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    loss_res = jnp.mean(kdv_operator_spectral_implicit(u_pred, eta, mu, T, L)**2)
    loss_u   = jnp.mean(unet_out**2)
    return error, u_pred, loss_res, loss_u


@jit
def _test_unet_p1_baseline(state, u_s, u_gt, u_ic, eta, mu, T, L):
    nt      = u_s.shape[1]
    u_s_pad = jnp.pad(u_s, ((0, 0), (0, PAD_NT_P1 - nt), (0, 0), (0, 0)))
    u_pred  = state.apply_fn(state.params, u_s_pad)[0, :nt, :, 0]
    error    = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    loss_res = jnp.mean(kdv_operator_spectral_implicit(u_pred, eta, mu, T, L)**2)
    return error, u_pred, loss_res


@jit
def _test_unet_p2_sd(state, u_s, u1, u_gt, u_ic, eta, mu, T, L):
    nt       = u_s.shape[1]
    u_s_pad  = jnp.pad(u_s, ((0, 0), (0, PAD_NT_P2 - nt), (0, 0), (0, 0)))
    unet_out = state.apply_fn(state.params, u_s_pad)[:, :nt, :, :]
    u_pred   = (unet_out + u1)[0, :, :, 0]
    error    = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    loss_res = jnp.mean(kdv_operator_spectral_implicit(u_pred, eta, mu, T, L)**2)
    loss_u   = jnp.mean(unet_out**2)
    return error, u_pred, loss_res, loss_u


@jit
def _test_unet_p2_baseline(state, u_s, u_gt, u_ic, eta, mu, T, L):
    nt      = u_s.shape[1]
    u_s_pad = jnp.pad(u_s, ((0, 0), (0, PAD_NT_P2 - nt), (0, 0), (0, 0)))
    u_pred  = state.apply_fn(state.params, u_s_pad)[0, :nt, :, 0]
    error    = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    loss_res = jnp.mean(kdv_operator_spectral_implicit(u_pred, eta, mu, T, L)**2)
    return error, u_pred, loss_res
