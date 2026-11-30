"""
Fourier-feature MLP backbone for SD-PINN.

Unlike FNO / UNet (field -> field operators), this is a *pointwise* implicit
network: given a coordinate (x, y) and the local field value u at that point,
it outputs a scalar.

Call signature (raw model):
    model.apply(variables, inp)   with inp = [x, y, u]  ->  scalar

Use MlpAdapter to obtain a standard (B, H, W, 1) output, matching FNO/UNet/CViT.

Precision note: all computation is pinned to float32 (params + coordinate
inputs), matching FNO/UNet/CViT which set `dtype=jnp.float32`. This keeps the
MLP forward in float32 even when `jax_enable_x64` is set globally for the FD
solve / residual bookkeeping.
"""

from typing import Callable

import jax.numpy as jnp
from jax import vmap
import flax.linen as nn
from jax.nn.initializers import glorot_normal, normal as normal_init


class FourierEmbs(nn.Module):
    """Random Fourier-feature embedding of the input coordinates."""
    embed_scale: float
    embed_dim: int = 256

    @nn.compact
    def __call__(self, x):
        # Pin kernel to float32 (4th positional arg is the init dtype).
        kernel = self.param("kernel", normal_init(self.embed_scale),
                            (x.shape[-1], self.embed_dim // 2), jnp.float32)
        return jnp.concatenate([jnp.cos(x @ kernel), jnp.sin(x @ kernel)], axis=-1)


class FourierMlp(nn.Module):
    """
    MLP with a random Fourier-feature input embedding (helps high frequencies).

    Input `inp` is a length-3 vector [x, y, u]: the first two entries are the
    query coordinate (Fourier-embedded), the last is the local field value,
    concatenated after the embedding.

    output_scale : if True, divide the output by 50*(grid_size**0.3), matching
                   FNO/UNet/CViT (which use x.shape[1]=H). Since this pointwise
                   MLP has no spatial dim, the resolution is passed via
                   `grid_size` (= nx).
    """
    num_layers: int = 4
    hidden_dim: int = 256
    out_dim: int = 1
    activation: Callable = nn.tanh
    embed_scale: float = 20.0
    embed_dim: int = 256
    grid_size: int = 128        # spatial resolution H, used by output_scale
    output_scale: bool = False

    @nn.compact
    def __call__(self, inp):
        inp = inp.astype(jnp.float32)
        xy = inp[:2]
        u_prev = inp[2:]
        z = jnp.concatenate(
            [FourierEmbs(self.embed_scale, self.embed_dim)(xy), u_prev], axis=-1)
        for _ in range(self.num_layers):
            z = self.activation(nn.Dense(self.hidden_dim, kernel_init=glorot_normal())(z))
        z = nn.Dense(self.out_dim, kernel_init=glorot_normal())(z)
        z = jnp.squeeze(z)
        if self.output_scale:
            z = z / (50.0 * (self.grid_size ** 0.3))
        return z


class MlpAdapter:
    """
    Wraps FourierMlp so it exposes the same interface as FNO2d / FourierUNet:

        adapter.init(rng, dummy_x)      ->  variables dict
        adapter.apply(variables, u_s)   ->  (B, H, W, 1)

    Internally builds per-point inputs [x, y, u] from a fixed query coordinate
    grid and the field values in u_s, then vmaps FourierMlp over all points.
    Coordinates are pinned to float32 so the forward stays float32 under x64.

    Args:
        model : FourierMlp instance.
        xs    : (nx,) array — query coordinates along dim-0.
                Use linspace(..., endpoint=True) for Dirichlet BCs.
        ys    : (ny,) array — query coordinates along dim-1, same rule.
    """
    def __init__(self, model: FourierMlp, xs: jnp.ndarray, ys: jnp.ndarray):
        self.model = model
        self.nx = len(xs)
        self.ny = len(ys)
        XX, YY = jnp.meshgrid(xs, ys, indexing='ij')
        self.xs_flat = XX.ravel().astype(jnp.float32)   # (nx*ny,)
        self.ys_flat = YY.ravel().astype(jnp.float32)   # (nx*ny,)

    def init(self, rng, dummy_x):
        """dummy_x: (1, H, W, 1) — ignored; MLP is initialised on a [x, y, u] vector."""
        return self.model.init(rng, jnp.ones(3, dtype=jnp.float32))

    def apply(self, variables, u_s):
        """
        Args:
            variables : dict returned by self.init
            u_s       : (B, H, W, 1) — field only, no grid channels
        Returns:
            (B, H, W, 1) float32
        """
        B = u_s.shape[0]
        u_flat = u_s[0, :, :, 0].reshape(-1).astype(jnp.float32)   # (nx*ny,)
        single = lambda x, y, u: self.model.apply(
            variables, jnp.stack([x, y, u], axis=-1))
        out = vmap(single)(self.xs_flat, self.ys_flat, u_flat)     # (nx*ny,)
        return out.reshape(B, self.nx, self.ny, 1)
