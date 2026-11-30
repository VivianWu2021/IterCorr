import jax.numpy as jnp
from jax import random
import optax
from flax.training import train_state


# ---------------------------------------------------------------------------
# Gaussian Random Field
# ---------------------------------------------------------------------------

class GaussianRandomField:
    """
    Samples random fields from a Gaussian measure on an n-dimensional grid.

    Spectral covariance:  C(k) = (4π²|k|² + τ²)^(-α/2)

    Args:
        size  : int or tuple — grid shape, e.g. (128, 128).
        alpha : smoothness exponent.
        tau   : correlation length parameter.
        sigma : overall amplitude scale.
    """
    def __init__(self, size, alpha, tau, sigma=1.0):
        if isinstance(size, int):
            size = (size,)
        self.size = tuple(size)
        self.dim = len(self.size)
        self.sqrt_eig = self._build_sqrt_eig(alpha, tau, sigma)

    def _build_sqrt_eig(self, alpha, tau, sigma=None):
        if sigma is None:
            sigma = tau ** (0.5 * (2 * alpha - self.dim))
            print('Auto-setting sigma to {:.2e} based on tau and alpha.'.format(sigma))
        freqs = [jnp.fft.fftfreq(n, d=1.0 / n) for n in self.size]
        grids = jnp.meshgrid(*freqs, indexing='ij')
        k2 = sum(g ** 2 for g in grids)
        eig = (4.0 * jnp.pi ** 2 * k2 + tau ** 2) ** (-alpha / 2.0)
        vol = jnp.prod(jnp.array(self.size))
        sqrt_eig = vol * jnp.sqrt(2.0) * sigma * eig
        idx0 = (0,) * self.dim
        sqrt_eig = sqrt_eig.at[idx0].set(0.0)
        return sqrt_eig

    def sample(self, key, N):
        """Returns (N, *size) float32 array of N independent samples."""
        shape = (N, *self.size)
        key_r, key_i = random.split(key)
        coeff = (random.normal(key_r, shape) + 1j * random.normal(key_i, shape)) * self.sqrt_eig
        axes = tuple(range(1, self.dim + 1))
        u = jnp.fft.ifftn(coeff, axes=axes).real
        return u - u.mean(axis=axes, keepdims=True)


# ---------------------------------------------------------------------------
# Sigma schedule
# ---------------------------------------------------------------------------

def exp_sigma_schedule(T, sigma_min = 1e-4, sigma_max = 1e-2):
    """
    Decreasing noise levels for the SD-PINN outer loop (diffusion-style schedule).

    beta_t  = sigma_min + t/(T-1) * (sigma_max - sigma_min),   t = 0 … T-1
    sigma_t = sqrt(1 - prod_{i<=t} (1 - beta_i))

    Parameters
    ----------
    T         : int   - number of noise levels (outer iterations)
    sigma_min : float - beta at t = 0
    sigma_max : float - beta at t = T-1

    Returns
    -------
    sigma : jnp.ndarray (T,) - noise levels, ordered from high to low (sigma[::-1])
    """
    t_arr = jnp.arange(T, dtype=jnp.float32)
    beta = sigma_min + t_arr / (T - 1) * (sigma_max - sigma_min)
    alpha_bar = jnp.cumprod(1.0 - beta)
    sigma = jnp.sqrt(1.0 - alpha_bar)
    return sigma[::-1]

# ---------------------------------------------------------------------------
# Train state factory
# ---------------------------------------------------------------------------

def create_train_state(rng, model, config, *init_args):
    """
    Initialise a Flax TrainState with AdamW + exponential (or warmup+exp) LR decay.

    Args:
        rng        : JAX PRNGKey.
        model      : Flax nn.Module (or adapter with .init / .apply).
        config     : ml_collections.ConfigDict with lr and optim sub-dicts.
        *init_args : Forwarded to model.init (needed for CViT).

    Returns:
        state : flax.training.train_state.TrainState
        lr_fn : optax LR schedule (useful for logging)
    """
    params = model.init(rng, *init_args)

    if hasattr(config.lr, 'warmup_steps'):
        lr_fn = optax.warmup_exponential_decay_schedule(
            init_value=config.lr.init_value,
            peak_value=config.lr.peak_value,
            end_value=config.lr.end_value,
            warmup_steps=config.lr.warmup_steps,
            transition_steps=config.lr.transition_steps,
            decay_rate=config.lr.decay_rate,
        )
    else:
        lr_fn = optax.exponential_decay(
            init_value=config.lr.initial,
            transition_steps=config.lr.transition_steps,
            decay_rate=config.lr.decay_rate,
        )

    clip_norm = getattr(config.optim, 'clip_norm', 1.0)
    tx = optax.chain(
        optax.clip_by_global_norm(clip_norm),
        optax.adamw(lr_fn, weight_decay=config.optim.weight_decay),
    )

    state = train_state.TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=tx,
    )
    return state, lr_fn


# ---------------------------------------------------------------------------
# Spectral upsampling
# ---------------------------------------------------------------------------

def upsample_spectral(arr, target_nx):
    """
    Band-limited (spectral) upsampling along the periodic spatial axis only:
    (1, nt, nx, C) -> (1, nt, target_nx, C). The time axis is left untouched
    (it is not periodic and has the same nt on the coarse and fine grids).
    """
    import numpy as _np
    a = _np.asarray(arr)
    nx = a.shape[2]
    a_hat = _np.fft.rfft(a, axis=2)                       # modes 0 .. nx/2
    if nx % 2 == 0:
        a_hat[:, :, -1] *= 0.5                            # split the Nyquist mode between +-k
    a_hat_p = _np.zeros(a.shape[:2] + (target_nx // 2 + 1,) + a.shape[3:], dtype=a_hat.dtype)
    a_hat_p[:, :, :a_hat.shape[2]] = a_hat
    out = _np.fft.irfft(a_hat_p, n=target_nx, axis=2) * (target_nx / nx)
    return jnp.array(out, dtype=a.dtype)
