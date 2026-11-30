"""
Kuramoto-Sivashinsky equation on [0, 2π] × [0, T_total].

    PDE:  u_t + α·u·u_x + β·u_xx + γ·u_xxxx = 0   (periodic in x)

Time is split into n_windows equal intervals of length t_interval.
Training always uses curriculum (coarse → fine grid per window).
ScalePINN is optional via config.use_scale_pinn.
"""

import numpy as np
import jax
import jax.numpy as jnp
from jax import jit
from functools import partial

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import GaussianRandomField

# UNet requires nt dim divisible by 2^(n_downsamples).
# ch_mults=(1,2,4) → 2 downsamples → divisor=4; nt=51 → pad to 52.
PAD_NT = 52


# ---------------------------------------------------------------------------
# Ground-truth solver: ETDRK4 pseudo-spectral (pure numpy, called per window)
# ---------------------------------------------------------------------------

def generate_gt(u0, T, nt, nx, L=2 * np.pi,
                alpha=100 / 16, beta=100 / 16 ** 2, gamma=100 / 16 ** 4,
                dt=1e-5, dealias=True):
    """
    Simulate KS over [0, T] using ETDRK4 pseudo-spectral method.

    Args:
        u0  : (nx,) initial condition
        T   : time duration
        nt  : number of output time steps (including t=0)
        nx  : spatial grid points
        L   : spatial domain length
    Returns:
        u_out : (nt, nx) float64
        t_out : (nt,) time values
        x_out : (nx,) spatial values
    """
    u0 = np.asarray(u0, dtype=np.float64)
    x_out = (L * np.arange(nx) / nx).astype(np.float64)
    t_out = np.linspace(0, T, nt)

    k = 2 * np.pi * np.fft.fftfreq(nx, d=L / nx)
    ik = 1j * k
    Lhat = beta * k ** 2 - gamma * k ** 4
    mask = (np.abs(k) < (2 / 3) * np.max(np.abs(k))).astype(np.float64) if dealias else 1.0

    def nonlinear(uhat):
        u = np.fft.ifft(uhat).real
        ux = np.fft.ifft(ik * uhat).real
        return mask * np.fft.fft(-alpha * u * ux)

    nsteps = int(np.round(T / dt))
    dt_eff = T / nsteps

    E = np.exp(dt_eff * Lhat)
    E2 = np.exp(dt_eff * Lhat / 2)
    M = 32
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = dt_eff * Lhat[:, None] + r[None, :]

    Q  = dt_eff * np.mean((np.exp(LR / 2) - 1) / LR, axis=1)
    f1 = dt_eff * np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3, axis=1)
    f2 = dt_eff * np.mean((2 + LR + np.exp(LR) * (LR - 2)) / LR ** 3, axis=1)
    f3 = dt_eff * np.mean((-4 - 3 * LR - LR ** 2 + np.exp(LR) * (4 - LR)) / LR ** 3, axis=1)

    uhat = np.fft.fft(u0)
    u_out = np.zeros((nt, nx))
    save_steps = np.linspace(0, nsteps, nt, endpoint=True).round().astype(int)
    u_out[0] = u0
    curr = 1

    for step in range(1, nsteps + 1):
        Nv = nonlinear(uhat)
        a = E2 * uhat + Q * Nv
        Na = nonlinear(a)
        b = E2 * uhat + Q * Na
        Nb = nonlinear(b)
        c = E2 * a + Q * (2 * Nb - Nv)
        Nc = nonlinear(c)
        uhat = E * uhat + f1 * Nv + 2 * f2 * (Na + Nb) + f3 * Nc
        if curr < nt and step == save_steps[curr]:
            u_out[curr] = np.fft.ifft(uhat).real
            curr += 1

    return u_out, t_out, x_out


# ---------------------------------------------------------------------------
# PDE operator (Crank-Nicolson, returns shape (nt-1, nx))
# ---------------------------------------------------------------------------

def ks_residual(u, alpha, beta, gamma, T, L):
    """
    KS residual using Crank-Nicolson time stepping and spectral spatial derivatives.

    Args:
        u     : (nt, nx) float array
        alpha, beta, gamma : PDE coefficients
        T     : time duration of this window
        L     : spatial domain length
    Returns:
        res : (nt-1, nx) float32
    """
    u = jnp.asarray(u, dtype=jnp.float64)
    nt, nx = u.shape
    dt = T / (nt - 1)

    k = 2 * jnp.pi * jnp.fft.fftfreq(nx, d=L / nx)
    ik = 1j * k

    uhat = jnp.fft.fft(u, axis=1)
    ux  = jnp.fft.ifft(ik[None, :]       * uhat, axis=1).real
    uxx = jnp.fft.ifft(-(k[None, :] ** 2) * uhat, axis=1).real
    ux4 = jnp.fft.ifft((k[None, :] ** 4)  * uhat, axis=1).real

    res_spatial = alpha * u * ux + beta * uxx + gamma * ux4
    u_t = (u[1:] - u[:-1]) / dt
    right = (res_spatial[:-1] + res_spatial[1:]) * 0.5

    return (u_t + right).astype(jnp.float32)


def uxx_spectral(u, L):
    """Spectral u_xx for a (nt, nx) field."""
    u = jnp.asarray(u, dtype=jnp.float64)
    nx = u.shape[1]
    k = 2 * jnp.pi * jnp.fft.fftfreq(nx, d=L / nx)
    uhat = jnp.fft.fft(u, axis=1)
    return jnp.fft.ifft(-(k[None, :] ** 2) * uhat, axis=1).real.astype(jnp.float32)


# ---------------------------------------------------------------------------
# JIT loss functions — FNO, SD / SD-no-noise  (u_pred = fno_out + u1)
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(0,))
def _loss_sd(apply_fn, params, u_s, u1, u_ic, alpha, beta, gamma, T, L):
    fno_out = apply_fn(params, u_s)
    u_pred = (fno_out + u1)[0, :, :, 0]
    loss_res = jnp.mean(ks_residual(u_pred, alpha, beta, gamma, T, L) ** 2)
    loss_ic = jnp.mean((u_pred[0, :] - u_ic) ** 2)
    loss_u = jnp.mean(fno_out ** 2)
    return loss_res + 1e4 * loss_ic + 1e-2 * loss_u


@partial(jit, static_argnums=(0,))
def _loss_scale_sd(apply_fn, params, u_s, u1, u_ic, alpha, beta, gamma, T, L,
                   u_prev, tau_sc, tau_alpha, gamma_sc):
    fno_out = apply_fn(params, u_s)
    u_curr = (fno_out + u1)[0, :, :, 0]

    R = ks_residual(u_curr, alpha, beta, gamma, T, L)

    delta_u = u_curr - u_prev
    delta_uxx = uxx_spectral(u_curr, L) - uxx_spectral(u_prev, L)
    S = ((1.0 / tau_sc)          * (delta_u[:-1]   + delta_u[1:])   * 0.5
         - (gamma_sc / tau_alpha) * (delta_uxx[:-1] + delta_uxx[1:]) * 0.5)

    loss_res = jnp.mean((R + S) ** 2)
    loss_ic = jnp.mean((u_curr[0, :] - u_ic) ** 2)
    loss_u = jnp.mean(fno_out ** 2)
    return loss_res + 1e4 * loss_ic + 1e-2 * loss_u, u_curr


# ---------------------------------------------------------------------------
# JIT loss functions — FNO, Baseline  (u_pred = fno_out directly, no loss_u)
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(0,))
def _loss_baseline(apply_fn, params, u_s, u_ic, alpha, beta, gamma, T, L):
    u_pred = apply_fn(params, u_s)[0, :, :, 0]
    loss_res = jnp.mean(ks_residual(u_pred, alpha, beta, gamma, T, L) ** 2)
    loss_ic = jnp.mean((u_pred[0, :] - u_ic) ** 2)
    return loss_res + 1e4 * loss_ic


@partial(jit, static_argnums=(0,))
def _loss_scale_baseline(apply_fn, params, u_s, u_ic, alpha, beta, gamma, T, L,
                         u_prev, tau_sc, tau_alpha, gamma_sc):
    u_curr = apply_fn(params, u_s)[0, :, :, 0]

    R = ks_residual(u_curr, alpha, beta, gamma, T, L)

    delta_u = u_curr - u_prev
    delta_uxx = uxx_spectral(u_curr, L) - uxx_spectral(u_prev, L)
    S = ((1.0 / tau_sc)          * (delta_u[:-1]   + delta_u[1:])   * 0.5
         - (gamma_sc / tau_alpha) * (delta_uxx[:-1] + delta_uxx[1:]) * 0.5)

    loss_res = jnp.mean((R + S) ** 2)
    loss_ic = jnp.mean((u_curr[0, :] - u_ic) ** 2)
    return loss_res + 1e4 * loss_ic, u_curr


# ---------------------------------------------------------------------------
# JIT loss functions — UNet, SD / SD-no-noise, coarse stage
#   Forward: pad nt → UNet → unpad;  u_pred = unet_out + u1
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(0,))
def _loss_unet_sd(apply_fn, params, u_s, u1, u_ic, alpha, beta, gamma, T, L):
    nt = u_s.shape[1]
    u_s_pad = jnp.pad(u_s, ((0, 0), (0, PAD_NT - nt), (0, 0), (0, 0)))
    unet_out = apply_fn(params, u_s_pad)[:, :nt, :, :]
    u_pred = (unet_out + u1)[0, :, :, 0]
    loss_res = jnp.mean(ks_residual(u_pred, alpha, beta, gamma, T, L) ** 2)
    loss_ic = jnp.mean((u_pred[0, :] - u_ic) ** 2)
    loss_u = jnp.mean(unet_out ** 2)
    return loss_res + 1e4 * loss_ic + 1e-2 * loss_u


@partial(jit, static_argnums=(0,))
def _loss_unet_scale_sd(apply_fn, params, u_s, u1, u_ic, alpha, beta, gamma, T, L,
                        u_prev, tau_sc, tau_alpha, gamma_sc):
    nt = u_s.shape[1]
    u_s_pad = jnp.pad(u_s, ((0, 0), (0, PAD_NT - nt), (0, 0), (0, 0)))
    unet_out = apply_fn(params, u_s_pad)[:, :nt, :, :]
    u_curr = (unet_out + u1)[0, :, :, 0]

    R = ks_residual(u_curr, alpha, beta, gamma, T, L)
    delta_u = u_curr - u_prev
    delta_uxx = uxx_spectral(u_curr, L) - uxx_spectral(u_prev, L)
    S = ((1.0 / tau_sc)          * (delta_u[:-1]   + delta_u[1:])   * 0.5
         - (gamma_sc / tau_alpha) * (delta_uxx[:-1] + delta_uxx[1:]) * 0.5)

    loss_res = jnp.mean((R + S) ** 2)
    loss_ic = jnp.mean((u_curr[0, :] - u_ic) ** 2)
    loss_u = jnp.mean(unet_out ** 2)
    return loss_res + 1e4 * loss_ic + 1e-2 * loss_u, u_curr


# ---------------------------------------------------------------------------
# JIT loss functions — UNet, SD / SD-no-noise, fine stage
#   Forward: pad nt → UNet (directly on the fine grid) → unpad
#   u_pred = unet_out + u1
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(0,))
def _loss_unet_fine_sd(apply_fn, params, u_s, u1, u_ic, alpha, beta, gamma, T, L):
    nt = u_s.shape[1]
    u_s_pad = jnp.pad(u_s, ((0, 0), (0, PAD_NT - nt), (0, 0), (0, 0)))
    unet_out = apply_fn(params, u_s_pad)[:, :nt, :, :]
    u_pred = (unet_out + u1)[0, :, :, 0]
    loss_res = jnp.mean(ks_residual(u_pred, alpha, beta, gamma, T, L) ** 2)
    loss_ic = jnp.mean((u_pred[0, :] - u_ic) ** 2)
    loss_u = jnp.mean(unet_out ** 2)
    return loss_res + 1e4 * loss_ic + 0.0 * loss_u


@partial(jit, static_argnums=(0,))
def _loss_unet_fine_scale_sd(apply_fn, params, u_s, u1, u_ic, alpha, beta, gamma, T, L,
                              u_prev, tau_sc, tau_alpha, gamma_sc):
    nt = u_s.shape[1]
    u_s_pad = jnp.pad(u_s, ((0, 0), (0, PAD_NT - nt), (0, 0), (0, 0)))
    unet_out = apply_fn(params, u_s_pad)[:, :nt, :, :]
    u_curr = (unet_out + u1)[0, :, :, 0]

    R = ks_residual(u_curr, alpha, beta, gamma, T, L)
    delta_u = u_curr - u_prev
    delta_uxx = uxx_spectral(u_curr, L) - uxx_spectral(u_prev, L)
    S = ((1.0 / tau_sc)          * (delta_u[:-1]   + delta_u[1:])   * 0.5
         - (gamma_sc / tau_alpha) * (delta_uxx[:-1] + delta_uxx[1:]) * 0.5)

    loss_res = jnp.mean((R + S) ** 2)
    loss_ic = jnp.mean((u_curr[0, :] - u_ic) ** 2)
    loss_u = jnp.mean(unet_out ** 2)
    return loss_res + 1e4 * loss_ic + 0.0 * loss_u, u_curr


# ---------------------------------------------------------------------------
# JIT loss functions — UNet, Baseline, coarse stage  (no u1, no loss_u)
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(0,))
def _loss_unet_baseline(apply_fn, params, u_s, u_ic, alpha, beta, gamma, T, L):
    nt = u_s.shape[1]
    u_s_pad = jnp.pad(u_s, ((0, 0), (0, PAD_NT - nt), (0, 0), (0, 0)))
    u_pred = apply_fn(params, u_s_pad)[0, :nt, :, 0]
    loss_res = jnp.mean(ks_residual(u_pred, alpha, beta, gamma, T, L) ** 2)
    loss_ic = jnp.mean((u_pred[0, :] - u_ic) ** 2)
    return loss_res + 1e4 * loss_ic


@partial(jit, static_argnums=(0,))
def _loss_unet_scale_baseline(apply_fn, params, u_s, u_ic, alpha, beta, gamma, T, L,
                               u_prev, tau_sc, tau_alpha, gamma_sc):
    nt = u_s.shape[1]
    u_s_pad = jnp.pad(u_s, ((0, 0), (0, PAD_NT - nt), (0, 0), (0, 0)))
    u_curr = apply_fn(params, u_s_pad)[0, :nt, :, 0]

    R = ks_residual(u_curr, alpha, beta, gamma, T, L)
    delta_u = u_curr - u_prev
    delta_uxx = uxx_spectral(u_curr, L) - uxx_spectral(u_prev, L)
    S = ((1.0 / tau_sc)          * (delta_u[:-1]   + delta_u[1:])   * 0.5
         - (gamma_sc / tau_alpha) * (delta_uxx[:-1] + delta_uxx[1:]) * 0.5)

    return jnp.mean((R + S) ** 2) + 1e4 * jnp.mean((u_curr[0, :] - u_ic) ** 2), u_curr


# ---------------------------------------------------------------------------
# JIT loss functions — UNet, Baseline, fine stage
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(0,))
def _loss_unet_fine_baseline(apply_fn, params, u_s, u_ic, alpha, beta, gamma, T, L):
    nt = u_s.shape[1]
    u_s_pad = jnp.pad(u_s, ((0, 0), (0, PAD_NT - nt), (0, 0), (0, 0)))
    u_pred = (apply_fn(params, u_s_pad)[:, :nt, :, :])[0, :, :, 0]
    loss_res = jnp.mean(ks_residual(u_pred, alpha, beta, gamma, T, L) ** 2)
    loss_ic = jnp.mean((u_pred[0, :] - u_ic) ** 2)
    return loss_res + 1e4 * loss_ic


@partial(jit, static_argnums=(0,))
def _loss_unet_fine_scale_baseline(apply_fn, params, u_s, u_ic, alpha, beta, gamma, T, L,
                                    u_prev, tau_sc, tau_alpha, gamma_sc):
    nt = u_s.shape[1]
    u_s_pad = jnp.pad(u_s, ((0, 0), (0, PAD_NT - nt), (0, 0), (0, 0)))
    u_curr = (apply_fn(params, u_s_pad)[:, :nt, :, :])[0, :, :, 0]

    R = ks_residual(u_curr, alpha, beta, gamma, T, L)
    delta_u = u_curr - u_prev
    delta_uxx = uxx_spectral(u_curr, L) - uxx_spectral(u_prev, L)
    S = ((1.0 / tau_sc)          * (delta_u[:-1]   + delta_u[1:])   * 0.5
         - (gamma_sc / tau_alpha) * (delta_uxx[:-1] + delta_uxx[1:]) * 0.5)

    return jnp.mean((R + S) ** 2) + 1e4 * jnp.mean((u_curr[0, :] - u_ic) ** 2), u_curr


# ---------------------------------------------------------------------------
# JIT train steps — FNO
# ---------------------------------------------------------------------------

@jit
def _train_step_sd(state, u_s, u1, u_ic, alpha, beta, gamma, T, L):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_sd(state.apply_fn, p, u_s, u1, u_ic, alpha, beta, gamma, T, L)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


@jit
def _train_step_scale_sd(state, u_s, u1, u_ic, alpha, beta, gamma, T, L,
                         u_prev, tau_sc, tau_alpha, gamma_sc):
    (loss, u_curr), grads = jax.value_and_grad(
        lambda p: _loss_scale_sd(state.apply_fn, p, u_s, u1, u_ic, alpha, beta, gamma, T, L,
                                 u_prev, tau_sc, tau_alpha, gamma_sc),
        has_aux=True,
    )(state.params)
    return state.apply_gradients(grads=grads), loss, u_curr


@jit
def _train_step_baseline(state, u_s, u_ic, alpha, beta, gamma, T, L):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_baseline(state.apply_fn, p, u_s, u_ic, alpha, beta, gamma, T, L)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


@jit
def _train_step_scale_baseline(state, u_s, u_ic, alpha, beta, gamma, T, L,
                                u_prev, tau_sc, tau_alpha, gamma_sc):
    (loss, u_curr), grads = jax.value_and_grad(
        lambda p: _loss_scale_baseline(state.apply_fn, p, u_s, u_ic, alpha, beta, gamma, T, L,
                                       u_prev, tau_sc, tau_alpha, gamma_sc),
        has_aux=True,
    )(state.params)
    return state.apply_gradients(grads=grads), loss, u_curr


# ---------------------------------------------------------------------------
# JIT train steps — UNet, coarse stage
# ---------------------------------------------------------------------------

@jit
def _train_step_unet_sd(state, u_s, u1, u_ic, alpha, beta, gamma, T, L):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_unet_sd(state.apply_fn, p, u_s, u1, u_ic, alpha, beta, gamma, T, L)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


@jit
def _train_step_unet_scale_sd(state, u_s, u1, u_ic, alpha, beta, gamma, T, L,
                               u_prev, tau_sc, tau_alpha, gamma_sc):
    (loss, u_curr), grads = jax.value_and_grad(
        lambda p: _loss_unet_scale_sd(state.apply_fn, p, u_s, u1, u_ic, alpha, beta, gamma, T, L,
                                      u_prev, tau_sc, tau_alpha, gamma_sc),
        has_aux=True,
    )(state.params)
    return state.apply_gradients(grads=grads), loss, u_curr


@jit
def _train_step_unet_baseline(state, u_s, u_ic, alpha, beta, gamma, T, L):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_unet_baseline(state.apply_fn, p, u_s, u_ic, alpha, beta, gamma, T, L)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


@jit
def _train_step_unet_scale_baseline(state, u_s, u_ic, alpha, beta, gamma, T, L,
                                     u_prev, tau_sc, tau_alpha, gamma_sc):
    (loss, u_curr), grads = jax.value_and_grad(
        lambda p: _loss_unet_scale_baseline(state.apply_fn, p, u_s, u_ic, alpha, beta, gamma, T, L,
                                            u_prev, tau_sc, tau_alpha, gamma_sc),
        has_aux=True,
    )(state.params)
    return state.apply_gradients(grads=grads), loss, u_curr


# ---------------------------------------------------------------------------
# JIT train steps — UNet, fine stage
# ---------------------------------------------------------------------------

@jit
def _train_step_unet_fine_sd(state, u_s, u1, u_ic, alpha, beta, gamma, T, L):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_unet_fine_sd(state.apply_fn, p, u_s, u1, u_ic, alpha, beta, gamma, T, L)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


@jit
def _train_step_unet_fine_scale_sd(state, u_s, u1, u_ic, alpha, beta, gamma, T, L,
                                    u_prev, tau_sc, tau_alpha, gamma_sc):
    (loss, u_curr), grads = jax.value_and_grad(
        lambda p: _loss_unet_fine_scale_sd(state.apply_fn, p, u_s, u1, u_ic, alpha, beta, gamma, T, L,
                                           u_prev, tau_sc, tau_alpha, gamma_sc),
        has_aux=True,
    )(state.params)
    return state.apply_gradients(grads=grads), loss, u_curr


@jit
def _train_step_unet_fine_baseline(state, u_s, u_ic, alpha, beta, gamma, T, L):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_unet_fine_baseline(state.apply_fn, p, u_s, u_ic, alpha, beta, gamma, T, L)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


@jit
def _train_step_unet_fine_scale_baseline(state, u_s, u_ic, alpha, beta, gamma, T, L,
                                          u_prev, tau_sc, tau_alpha, gamma_sc):
    (loss, u_curr), grads = jax.value_and_grad(
        lambda p: _loss_unet_fine_scale_baseline(state.apply_fn, p, u_s, u_ic, alpha, beta, gamma, T, L,
                                                 u_prev, tau_sc, tau_alpha, gamma_sc),
        has_aux=True,
    )(state.params)
    return state.apply_gradients(grads=grads), loss, u_curr


# ---------------------------------------------------------------------------
# JIT test — FNO
# ---------------------------------------------------------------------------

@jit
def _test_sd(state, u_s, u1, u_gt, alpha, beta, gamma, T, L):
    u_pred = (state.apply_fn(state.params, u_s) + u1)[0, :, :, 0]
    error = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    loss_res = jnp.mean(ks_residual(u_pred, alpha, beta, gamma, T, L) ** 2)
    return error, u_pred, loss_res


@jit
def _test_baseline(state, u_s, u_gt, alpha, beta, gamma, T, L):
    u_pred = state.apply_fn(state.params, u_s)[0, :, :, 0]
    error = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    loss_res = jnp.mean(ks_residual(u_pred, alpha, beta, gamma, T, L) ** 2)
    return error, u_pred, loss_res


# ---------------------------------------------------------------------------
# JIT test — UNet, coarse stage
# ---------------------------------------------------------------------------

@jit
def _test_unet_sd(state, u_s, u1, u_gt, alpha, beta, gamma, T, L):
    nt = u_s.shape[1]
    u_s_pad = jnp.pad(u_s, ((0, 0), (0, PAD_NT - nt), (0, 0), (0, 0)))
    unet_out = state.apply_fn(state.params, u_s_pad)[:, :nt, :, :]
    u_pred = (unet_out + u1)[0, :, :, 0]
    error = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    loss_res = jnp.mean(ks_residual(u_pred, alpha, beta, gamma, T, L) ** 2)
    return error, u_pred, loss_res


@jit
def _test_unet_baseline(state, u_s, u_gt, alpha, beta, gamma, T, L):
    nt = u_s.shape[1]
    u_s_pad = jnp.pad(u_s, ((0, 0), (0, PAD_NT - nt), (0, 0), (0, 0)))
    u_pred = state.apply_fn(state.params, u_s_pad)[0, :nt, :, 0]
    error = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    loss_res = jnp.mean(ks_residual(u_pred, alpha, beta, gamma, T, L) ** 2)
    return error, u_pred, loss_res


# ---------------------------------------------------------------------------
# JIT test — UNet, fine stage
# ---------------------------------------------------------------------------

@jit
def _test_unet_fine_sd(state, u_s, u1, u_gt, alpha, beta, gamma, T, L):
    nt = u_s.shape[1]
    u_s_pad = jnp.pad(u_s, ((0, 0), (0, PAD_NT - nt), (0, 0), (0, 0)))
    unet_out = state.apply_fn(state.params, u_s_pad)[:, :nt, :, :]
    u_pred = (unet_out + u1)[0, :, :, 0]
    error = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    loss_res = jnp.mean(ks_residual(u_pred, alpha, beta, gamma, T, L) ** 2)
    return error, u_pred, loss_res


@jit
def _test_unet_fine_baseline(state, u_s, u_gt, alpha, beta, gamma, T, L):
    nt = u_s.shape[1]
    u_s_pad = jnp.pad(u_s, ((0, 0), (0, PAD_NT - nt), (0, 0), (0, 0)))
    u_pred = (state.apply_fn(state.params, u_s_pad)[:, :nt, :, :])[0, :, :, 0]
    error = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    loss_res = jnp.mean(ks_residual(u_pred, alpha, beta, gamma, T, L) ** 2)
    return error, u_pred, loss_res


# ---------------------------------------------------------------------------
# JIT loss functions — CVit, SD / SD-no-noise  (no loss_u)
# CVit is resolution-invariant (internal resize), so no coarse/fine distinction.
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(0,))
def _loss_cvit_sd(apply_fn, params, u_s, u1, u_ic, alpha, beta, gamma, T, L):
    cvit_out = apply_fn(params, u_s)
    u_pred = (cvit_out + u1)[0, :, :, 0]
    loss_res = jnp.mean(ks_residual(u_pred, alpha, beta, gamma, T, L) ** 2)
    loss_ic = jnp.mean((u_pred[0, :] - u_ic) ** 2)
    return loss_res + 1e4 * loss_ic


@partial(jit, static_argnums=(0,))
def _loss_cvit_scale_sd(apply_fn, params, u_s, u1, u_ic, alpha, beta, gamma, T, L,
                        u_prev, tau_sc, tau_alpha, gamma_sc):
    cvit_out = apply_fn(params, u_s)
    u_curr = (cvit_out + u1)[0, :, :, 0]

    R = ks_residual(u_curr, alpha, beta, gamma, T, L)
    delta_u = u_curr - u_prev
    delta_uxx = uxx_spectral(u_curr, L) - uxx_spectral(u_prev, L)
    S = ((1.0 / tau_sc)          * (delta_u[:-1]   + delta_u[1:])   * 0.5
         - (gamma_sc / tau_alpha) * (delta_uxx[:-1] + delta_uxx[1:]) * 0.5)

    loss_res = jnp.mean((R + S) ** 2)
    loss_ic = jnp.mean((u_curr[0, :] - u_ic) ** 2)
    return loss_res + 1e4 * loss_ic, u_curr


# ---------------------------------------------------------------------------
# JIT loss functions — CVit, Baseline  (no u1, no loss_u)
# ---------------------------------------------------------------------------

@partial(jit, static_argnums=(0,))
def _loss_cvit_baseline(apply_fn, params, u_s, u_ic, alpha, beta, gamma, T, L):
    u_pred = apply_fn(params, u_s)[0, :, :, 0]
    loss_res = jnp.mean(ks_residual(u_pred, alpha, beta, gamma, T, L) ** 2)
    loss_ic = jnp.mean((u_pred[0, :] - u_ic) ** 2)
    return loss_res + 1e4 * loss_ic


@partial(jit, static_argnums=(0,))
def _loss_cvit_scale_baseline(apply_fn, params, u_s, u_ic, alpha, beta, gamma, T, L,
                               u_prev, tau_sc, tau_alpha, gamma_sc):
    u_curr = apply_fn(params, u_s)[0, :, :, 0]

    R = ks_residual(u_curr, alpha, beta, gamma, T, L)
    delta_u = u_curr - u_prev
    delta_uxx = uxx_spectral(u_curr, L) - uxx_spectral(u_prev, L)
    S = ((1.0 / tau_sc)          * (delta_u[:-1]   + delta_u[1:])   * 0.5
         - (gamma_sc / tau_alpha) * (delta_uxx[:-1] + delta_uxx[1:]) * 0.5)

    return jnp.mean((R + S) ** 2) + 1e4 * jnp.mean((u_curr[0, :] - u_ic) ** 2), u_curr


# ---------------------------------------------------------------------------
# JIT train steps — CVit
# ---------------------------------------------------------------------------

@jit
def _train_step_cvit_sd(state, u_s, u1, u_ic, alpha, beta, gamma, T, L):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_cvit_sd(state.apply_fn, p, u_s, u1, u_ic, alpha, beta, gamma, T, L)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


@jit
def _train_step_cvit_scale_sd(state, u_s, u1, u_ic, alpha, beta, gamma, T, L,
                               u_prev, tau_sc, tau_alpha, gamma_sc):
    (loss, u_curr), grads = jax.value_and_grad(
        lambda p: _loss_cvit_scale_sd(state.apply_fn, p, u_s, u1, u_ic, alpha, beta, gamma, T, L,
                                      u_prev, tau_sc, tau_alpha, gamma_sc),
        has_aux=True,
    )(state.params)
    return state.apply_gradients(grads=grads), loss, u_curr


@jit
def _train_step_cvit_baseline(state, u_s, u_ic, alpha, beta, gamma, T, L):
    loss, grads = jax.value_and_grad(
        lambda p: _loss_cvit_baseline(state.apply_fn, p, u_s, u_ic, alpha, beta, gamma, T, L)
    )(state.params)
    return state.apply_gradients(grads=grads), loss


@jit
def _train_step_cvit_scale_baseline(state, u_s, u_ic, alpha, beta, gamma, T, L,
                                     u_prev, tau_sc, tau_alpha, gamma_sc):
    (loss, u_curr), grads = jax.value_and_grad(
        lambda p: _loss_cvit_scale_baseline(state.apply_fn, p, u_s, u_ic, alpha, beta, gamma, T, L,
                                            u_prev, tau_sc, tau_alpha, gamma_sc),
        has_aux=True,
    )(state.params)
    return state.apply_gradients(grads=grads), loss, u_curr


# ---------------------------------------------------------------------------
# JIT test — CVit
# ---------------------------------------------------------------------------

@jit
def _test_cvit_sd(state, u_s, u1, u_gt, alpha, beta, gamma, T, L):
    u_pred = (state.apply_fn(state.params, u_s) + u1)[0, :, :, 0]
    error = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    loss_res = jnp.mean(ks_residual(u_pred, alpha, beta, gamma, T, L) ** 2)
    return error, u_pred, loss_res


@jit
def _test_cvit_baseline(state, u_s, u_gt, alpha, beta, gamma, T, L):
    u_pred = state.apply_fn(state.params, u_s)[0, :, :, 0]
    error = jnp.linalg.norm(u_pred - u_gt) / jnp.linalg.norm(u_gt)
    loss_res = jnp.mean(ks_residual(u_pred, alpha, beta, gamma, T, L) ** 2)
    return error, u_pred, loss_res


# ---------------------------------------------------------------------------
# Setup (call once before training)
# ---------------------------------------------------------------------------

def setup(config):
    """
    Build initial condition, GRFs, and coordinate grids for both coarse and
    fine resolutions.

    Returns a dict with keys:
        u_ic0         : (nx_full,) numpy array — full-res IC for generate_gt
        u_ic_coarse   : (nx_coarse,) jax array
        u_ic_fine     : (nx_fine,)   jax array
        stride_coarse : int — spatial stride from full to coarse grid
        stride_fine   : int — spatial stride from full to fine grid
        grf_coarse    : GaussianRandomField
        grf_fine      : GaussianRandomField
        grids_coarse  : (1, nt, nx_coarse, 2) jax array
        grids_fine    : (1, nt, nx_fine,   2) jax array
    """
    L = config.x1 - config.x0
    nx_full = config.nx_full

    x_full = config.x0 + np.arange(nx_full) * L / nx_full
    u_ic0 = np.cos(x_full) * (1 + np.sin(x_full))

    stride_c = nx_full // config.nx_coarse
    stride_f = nx_full // config.nx_fine

    u_ic_coarse = jnp.array(u_ic0[::stride_c], dtype=jnp.float32)
    u_ic_fine = jnp.array(u_ic0[::stride_f], dtype=jnp.float32)

    t = np.linspace(0, config.t_interval, config.nt)
    x_coarse = x_full[::stride_c]
    x_fine = x_full[::stride_f]

    TT_c, XX_c = jnp.meshgrid(jnp.array(t), jnp.array(x_coarse), indexing='ij')
    grids_coarse = jnp.stack([TT_c, XX_c], axis=-1)[None, ...]  # (1, nt, nx_coarse, 2)

    TT_f, XX_f = jnp.meshgrid(jnp.array(t), jnp.array(x_fine), indexing='ij')
    grids_fine = jnp.stack([TT_f, XX_f], axis=-1)[None, ...]    # (1, nt, nx_fine, 2)

    grf_coarse = GaussianRandomField(size=(config.nt, config.nx_coarse),
                                     alpha=2.0, tau=7.0, sigma=None)
    grf_fine = GaussianRandomField(size=(config.nt, config.nx_fine),
                                   alpha=2.0, tau=7.0, sigma=None)

    return dict(
        u_ic0=u_ic0,
        u_ic_coarse=u_ic_coarse,
        u_ic_fine=u_ic_fine,
        stride_coarse=stride_c,
        stride_fine=stride_f,
        grf_coarse=grf_coarse,
        grf_fine=grf_fine,
        grids_coarse=grids_coarse,
        grids_fine=grids_fine,
    )
