from typing import Any

import jax
import jax.numpy as jnp
import flax.linen as nn


class SpectralConv2d(nn.Module):
    """
    Fourier integral operator layer for 2-D fields.

    Weights stored as real tensors of shape (..., 2) — last dim holds
    real and imaginary parts separately.
    """
    in_channels: int
    out_channels: int
    modes1: int
    modes2: int
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = x.astype(self.dtype)
        cdtype = jnp.result_type(self.dtype, jnp.complex64)
        B, H, W, _ = x.shape
        scale = 1.0 / (self.in_channels * self.out_channels)

        w1 = self.param('weights1',
            lambda rng, s: scale * jax.random.uniform(rng, s, dtype=self.dtype),
            (self.in_channels, self.out_channels, self.modes1, self.modes2, 2))
        w2 = self.param('weights2',
            lambda rng, s: scale * jax.random.uniform(rng, s, dtype=self.dtype),
            (self.in_channels, self.out_channels, self.modes1, self.modes2, 2))

        w1c = w1[..., 0].astype(cdtype) + 1j * w1[..., 1].astype(cdtype)
        w2c = w2[..., 0].astype(cdtype) + 1j * w2[..., 1].astype(cdtype)

        x_ft = jnp.fft.rfft2(x, axes=(1, 2))
        out_ft = jnp.zeros((B, H, W // 2 + 1, self.out_channels), dtype=cdtype)
        out_ft = out_ft.at[:, :self.modes1, :self.modes2, :].set(
            jnp.einsum('bxyi,ioxy->bxyo', x_ft[:, :self.modes1, :self.modes2, :], w1c))
        out_ft = out_ft.at[:, -self.modes1:, :self.modes2, :].set(
            jnp.einsum('bxyi,ioxy->bxyo', x_ft[:, -self.modes1:, :self.modes2, :], w2c))
        return jnp.fft.irfft2(out_ft, s=(H, W), axes=(1, 2)).real.astype(self.dtype)


class FNO2d(nn.Module):
    """
    Fourier Neural Operator — 2D.

    Architecture:
        P       pointwise lifting      (in_channels -> width)
        L1..Ln  Fourier layers         (width -> width), SpectralConv2d + Dense + GELU
        Q       pointwise projection   (width -> 128 -> out_channels)

    Args:
        modes1, modes2 : Fourier truncation modes.
        width          : Latent channel dimension.
        n_layers       : Number of Fourier layers.
        in_channels    : Input channels (e.g. 3 = field + x-grid + y-grid).
        out_channels   : Output channels.
        output_scale   : If True, divide output by 50*(H**0.3).
        dtype          : JAX dtype for all parameters and activations.
    """
    modes1: int = 12
    modes2: int = 12
    width: int = 32
    n_layers: int = 4
    in_channels: int = 3
    out_channels: int = 1
    output_scale: bool = False
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = x.astype(self.dtype)

        x = nn.Dense(self.width, dtype=self.dtype)(x)

        for _ in range(self.n_layers):
            x_spec = SpectralConv2d(
                in_channels=self.width, out_channels=self.width,
                modes1=self.modes1, modes2=self.modes2, dtype=self.dtype)(x)
            x_res = nn.Dense(self.width, dtype=self.dtype)(x)
            x = nn.gelu(x_spec + x_res).astype(self.dtype)

        x = nn.Dense(128, dtype=self.dtype)(x)
        x = nn.gelu(x).astype(self.dtype)
        x = nn.Dense(self.out_channels, dtype=self.dtype)(x)

        if self.output_scale:
            x = x / (50.0 * (x.shape[1] ** 0.3))

        return x  # (B, H, W, out_channels)
