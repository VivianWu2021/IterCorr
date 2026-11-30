from typing import Any, Tuple

import jax
import jax.numpy as jnp
import flax.linen as nn


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    out_channels: int
    norm: bool = False
    n_groups: int = 1
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        x = x.astype(self.dtype)
        h = nn.GroupNorm(num_groups=self.n_groups, dtype=self.dtype)(x) if self.norm else x
        h = nn.gelu(h)
        h = nn.Conv(self.out_channels, kernel_size=(3, 3), padding='SAME', dtype=self.dtype)(h)
        h = nn.GroupNorm(num_groups=self.n_groups, dtype=self.dtype)(h) if self.norm else h
        h = nn.gelu(h)
        h = nn.Conv(self.out_channels, kernel_size=(3, 3), padding='SAME', dtype=self.dtype)(h)
        sc = nn.Conv(self.out_channels, kernel_size=(1, 1), dtype=self.dtype)(x) \
            if x.shape[-1] != self.out_channels else x
        return h + sc


class SpectralConv2d(nn.Module):
    in_channels: int
    out_channels: int
    modes1: int
    modes2: int
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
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


class FourierResidualBlock(nn.Module):
    out_channels: int
    modes1: int = 16
    modes2: int = 16
    norm: bool = False
    n_groups: int = 1
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        x = x.astype(self.dtype)
        in_ch = x.shape[-1]
        h = nn.GroupNorm(num_groups=self.n_groups, dtype=self.dtype)(x) if self.norm else x
        h = nn.gelu(h)
        h = (SpectralConv2d(in_ch, self.out_channels, self.modes1, self.modes2, self.dtype)(h)
             + nn.Conv(self.out_channels, kernel_size=(1, 1), dtype=self.dtype)(h))
        h = nn.GroupNorm(num_groups=self.n_groups, dtype=self.dtype)(h) if self.norm else h
        h = nn.gelu(h)
        h = (SpectralConv2d(self.out_channels, self.out_channels, self.modes1, self.modes2, self.dtype)(h)
             + nn.Conv(self.out_channels, kernel_size=(1, 1), dtype=self.dtype)(h))
        sc = nn.Conv(self.out_channels, kernel_size=(1, 1), dtype=self.dtype)(x) \
            if x.shape[-1] != self.out_channels else x
        return h + sc


class AttentionBlock(nn.Module):
    n_heads: int = 1
    n_groups: int = 1
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        x = x.astype(self.dtype)
        B, H, W, C = x.shape
        if C % self.n_heads != 0:
            raise ValueError(f"channels ({C}) must be divisible by n_heads ({self.n_heads})")
        x_flat = x.reshape(B, H * W, C)
        h = nn.GroupNorm(num_groups=self.n_groups, dtype=self.dtype)(x_flat)
        h = nn.SelfAttention(
            num_heads=self.n_heads,
            qkv_features=C,
            out_features=C,
            dropout_rate=0.0,
            deterministic=True,
            dtype=self.dtype,
        )(h)
        return (h + x_flat).reshape(B, H, W, C)


# ---------------------------------------------------------------------------
# FourierUNet
# ---------------------------------------------------------------------------

class FourierUNet(nn.Module):
    """
    U-Net with Fourier residual blocks in the early encoder levels.

    The first `n_fourier_layers` resolution levels use FourierResidualBlock;
    deeper levels use standard ResidualBlock. The decoder always uses
    ResidualBlock.

    Args:
        out_channels     : Output channels.
        hidden_channels  : Base channel width (multiplied by ch_mults).
        ch_mults         : Per-resolution channel multipliers.
        is_attn          : Whether to add attention at each resolution.
        mid_attn         : Whether to add attention in the middle block.
        n_blocks         : Residual blocks per resolution level.
        modes1, modes2   : Fourier truncation modes for FourierResidualBlock.
        n_fourier_layers : Number of early encoder levels using Fourier blocks.
        mode_scaling     : If True, halve modes at each successive Fourier level.
        norm             : Use GroupNorm.
        n_groups         : Groups for GroupNorm.
        output_scale     : If True, divide output by 50*(H**0.3).
        dtype            : JAX dtype for all parameters and activations.
    """
    out_channels: int
    hidden_channels: int = 32
    ch_mults: Tuple[int, ...] = (1, 2, 2, 4)
    is_attn: Tuple[bool, ...] = (False, False, False, False)
    mid_attn: bool = False
    n_blocks: int = 2
    modes1: int = 12
    modes2: int = 12
    n_fourier_layers: int = 2
    mode_scaling: bool = True
    norm: bool = False
    n_groups: int = 1
    output_scale: bool = False
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        n_res = len(self.ch_mults)

        x = nn.Conv(self.hidden_channels, kernel_size=(3, 3), padding='SAME', dtype=self.dtype)(x)

        # Encoder
        skips = []
        for i in range(n_res):
            ch = self.hidden_channels * self.ch_mults[i]
            use_fourier = i < self.n_fourier_layers
            m1 = max(self.modes1 // (2 ** i), 4) if (use_fourier and self.mode_scaling) else self.modes1
            m2 = max(self.modes2 // (2 ** i), 4) if (use_fourier and self.mode_scaling) else self.modes2
            for _ in range(self.n_blocks):
                if use_fourier:
                    x = FourierResidualBlock(ch, modes1=m1, modes2=m2,
                                             norm=self.norm, n_groups=self.n_groups,
                                             dtype=self.dtype)(x)
                else:
                    x = ResidualBlock(ch, norm=self.norm, n_groups=self.n_groups,
                                      dtype=self.dtype)(x)
                if self.is_attn[i]:
                    x = AttentionBlock(n_groups=self.n_groups, dtype=self.dtype)(x)
            skips.append(x)
            if i < n_res - 1:
                x = nn.Conv(ch, kernel_size=(3, 3), strides=(2, 2), padding='SAME',
                            dtype=self.dtype)(x)

        # Middle
        ch = self.hidden_channels * self.ch_mults[-1]
        x = ResidualBlock(ch, norm=self.norm, n_groups=self.n_groups, dtype=self.dtype)(x)
        if self.mid_attn:
            x = AttentionBlock(n_groups=self.n_groups, dtype=self.dtype)(x)
        x = ResidualBlock(ch, norm=self.norm, n_groups=self.n_groups, dtype=self.dtype)(x)

        # Decoder
        for i in reversed(range(n_res)):
            ch = self.hidden_channels * self.ch_mults[i]
            x = jnp.concatenate([x, skips.pop()], axis=-1)
            for _ in range(self.n_blocks):
                x = ResidualBlock(ch, norm=self.norm, n_groups=self.n_groups,
                                  dtype=self.dtype)(x)
                if self.is_attn[i]:
                    x = AttentionBlock(n_groups=self.n_groups, dtype=self.dtype)(x)
            if i > 0:
                x = nn.ConvTranspose(ch, kernel_size=(4, 4), strides=(2, 2), padding='SAME',
                                     dtype=self.dtype)(x)

        # Output projection
        if self.norm:
            x = nn.GroupNorm(num_groups=self.n_groups, dtype=self.dtype)(x)
        x = nn.gelu(x)
        x = nn.Conv(self.out_channels, kernel_size=(3, 3), padding='SAME', dtype=self.dtype)(x)

        if self.output_scale:
            x = x / (50.0 * (x.shape[1] ** 0.3))

        return x  # (B, H, W, out_channels)
