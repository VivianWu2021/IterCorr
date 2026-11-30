"""
Continuous Vision Transformer (CViT) for PDE solving.

CViT is an implicit neural representation: given a field u_s (B, H, W, C)
and a query coordinate (x, y), it outputs the field value at that point.

Call signature:
    model.apply(variables, u_s, x, y)  →  scalar

Use CVitAdapter to obtain a standard (B, H, W, 1) output, matching FNO/UNet.
"""

from typing import Any, Tuple

import jax
import jax.numpy as jnp
from jax import vmap
import flax.linen as nn
from einops import repeat


# ---------------------------------------------------------------------------
# Positional embeddings
# ---------------------------------------------------------------------------

def _sincos_1d(embed_dim: int, pos: jnp.ndarray) -> jnp.ndarray:
    pos = pos.reshape(-1).astype(jnp.float32)
    half = embed_dim // 2
    omega = 1.0 / (10000 ** (jnp.arange(half, dtype=jnp.float32) / half))
    out = pos[:, None] * omega[None, :]
    return jnp.concatenate([jnp.sin(out), jnp.cos(out)], axis=1)  # (M, D)


def _sincos_2d_init(embed_dim: int, grid_size: Tuple[int, int]) -> jnp.ndarray:
    h, w = grid_size
    emb_h = _sincos_1d(embed_dim // 2, jnp.arange(h, dtype=jnp.float32))
    emb_w = _sincos_1d(embed_dim // 2, jnp.arange(w, dtype=jnp.float32))
    emb = jnp.concatenate(
        [jnp.repeat(emb_h, w, axis=0),
         jnp.tile(emb_w, (h, 1))], axis=1)
    return emb[None, ...]  # (1, h*w, D)


# ---------------------------------------------------------------------------
# Common sub-modules
# ---------------------------------------------------------------------------

class MlpBlock(nn.Module):
    dim: int = 256
    out_dim: int = 256
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.dim, kernel_init=nn.initializers.xavier_uniform(), dtype=self.dtype)(x)
        x = nn.gelu(x)
        x = nn.Dense(self.out_dim, kernel_init=nn.initializers.xavier_uniform(), dtype=self.dtype)(x)
        return x


class SelfAttnBlock(nn.Module):
    num_heads: int = 8
    emb_dim: int = 256
    mlp_ratio: int = 2
    layer_norm_eps: float = 1e-5
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        h = nn.LayerNorm(epsilon=self.layer_norm_eps, dtype=self.dtype)(x)
        h = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads, qkv_features=self.emb_dim, dtype=self.dtype)(h, h)
        x = x + h
        y = nn.LayerNorm(epsilon=self.layer_norm_eps, dtype=self.dtype)(x)
        y = MlpBlock(self.emb_dim * self.mlp_ratio, self.emb_dim, dtype=self.dtype)(y)
        return x + y


class CrossAttnBlock(nn.Module):
    num_heads: int = 8
    emb_dim: int = 256
    mlp_ratio: int = 1
    layer_norm_eps: float = 1e-5
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, q_inputs, kv_inputs):
        q = nn.LayerNorm(epsilon=self.layer_norm_eps, dtype=self.dtype)(q_inputs)
        kv = nn.LayerNorm(epsilon=self.layer_norm_eps, dtype=self.dtype)(kv_inputs)
        x = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads, qkv_features=self.emb_dim, dtype=self.dtype)(q, kv)
        x = x + q_inputs
        y = nn.LayerNorm(epsilon=self.layer_norm_eps, dtype=self.dtype)(x)
        y = MlpBlock(self.emb_dim * self.mlp_ratio, self.emb_dim, dtype=self.dtype)(y)
        return x + y


class Mlp(nn.Module):
    num_layers: int = 1
    hidden_dim: int = 256
    out_dim: int = 1
    layer_norm_eps: float = 1e-5
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        for _ in range(self.num_layers):
            y = nn.Dense(self.hidden_dim, dtype=self.dtype)(x)
            y = nn.gelu(y)
            x = nn.LayerNorm(epsilon=self.layer_norm_eps, dtype=self.dtype)(x + y)
        return nn.Dense(self.out_dim, dtype=self.dtype)(x)


# ---------------------------------------------------------------------------
# Patch embedding + Encoder
# ---------------------------------------------------------------------------

class PatchEmbed(nn.Module):
    patch_size: Tuple[int, int] = (8, 8)
    emb_dim: int = 192
    use_norm: bool = False
    layer_norm_eps: float = 1e-5
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        b, h, w, c = x.shape
        ph, pw = self.patch_size
        x = nn.Conv(
            features=self.emb_dim, kernel_size=(ph, pw), strides=(ph, pw),
            use_bias=self.use_norm, kernel_init=nn.initializers.xavier_uniform(),
            dtype=self.dtype, name='patch_conv')(x)
        x = x.reshape(b, (h // ph) * (w // pw), self.emb_dim)
        if self.use_norm:
            x = nn.LayerNorm(name='norm', epsilon=self.layer_norm_eps, dtype=self.dtype)(x)
        return x


class Encoder(nn.Module):
    patch_size: Tuple[int, int] = (8, 8)
    num_patch: Tuple[int, int] = (16, 16)
    emb_dim: int = 192
    depth: int = 6
    num_heads: int = 12
    mlp_ratio: int = 2
    out_dim: int = 1
    layer_norm_eps: float = 1e-5
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        s_emb = self.variable(
            'pos_emb', 'enc_s_emb',
            _sincos_2d_init, self.emb_dim, (self.num_patch[0], self.num_patch[1]))
        x = x + s_emb.value
        for _ in range(self.depth):
            x = SelfAttnBlock(
                self.num_heads, self.emb_dim, self.mlp_ratio,
                self.layer_norm_eps, self.dtype)(x)
        return x


# ---------------------------------------------------------------------------
# Fourier coordinate embedding + Decoder
# ---------------------------------------------------------------------------

class FourierEmbs(nn.Module):
    embed_scale: float = 2.0 * jnp.pi
    embed_dim: int = 256
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        kernel = self.param('kernel', nn.initializers.normal(self.embed_scale),
                            (x.shape[-1], self.embed_dim // 2))
        return jnp.concatenate(
            [jnp.cos(jnp.dot(x, kernel)), jnp.sin(jnp.dot(x, kernel))], axis=-1)


class Decoder(nn.Module):
    grid_size: Tuple[int, int] = (128, 128)
    latent_dim: int = 256
    dec_emb_dim: int = 512
    dec_num_heads: int = 8
    dec_depth: int = 1
    num_mlp_layers: int = 2
    mlp_ratio: int = 1
    out_dim: int = 1
    layer_norm_eps: float = 1e-5
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x, var_t, var_x):
        b = x.shape[0]
        coords = jnp.array([var_t, var_x], dtype=self.dtype)

        coords = FourierEmbs(
            embed_scale=2.0 * jnp.pi, embed_dim=self.dec_emb_dim, dtype=self.dtype)(coords)
        coords = coords[None, ...]
        coords = repeat(coords, '1 d -> b 1 d', b=b)

        x = nn.LayerNorm(epsilon=self.layer_norm_eps)(x)
        x = nn.Dense(self.dec_emb_dim)(x)

        q, kv = coords, x
        for _ in range(self.dec_depth):
            q = CrossAttnBlock(
                num_heads=self.dec_num_heads, emb_dim=self.dec_emb_dim,
                mlp_ratio=self.mlp_ratio, layer_norm_eps=self.layer_norm_eps,
                dtype=self.dtype)(q, kv)

        x = nn.LayerNorm(epsilon=self.layer_norm_eps, dtype=self.dtype)(q)
        x = Mlp(num_layers=self.num_mlp_layers, hidden_dim=self.dec_emb_dim,
                out_dim=self.out_dim, layer_norm_eps=self.layer_norm_eps,
                dtype=self.dtype)(x)
        return x


# ---------------------------------------------------------------------------
# CVit
# ---------------------------------------------------------------------------

class CVit(nn.Module):
    """
    Continuous Vision Transformer.

    Call signature:
        model.apply(variables, u_s, var_t, var_x)
            u_s   : (B, H, W, C)  — input field
            var_t : scalar        — query coordinate dim-0
            var_x : scalar        — query coordinate dim-1
        Returns scalar.

    Use CVitAdapter for the standard (B, H, W, 1) interface.
    """
    patch_size: Tuple[int, int] = (8, 8)
    grid_size: Tuple[int, int] = (128, 128)
    latent_dim: int = 256
    emb_dim: int = 192
    depth: int = 6
    num_heads: int = 12
    dec_emb_dim: int = 512
    dec_num_heads: int = 8
    dec_depth: int = 1
    num_mlp_layers: int = 2
    mlp_ratio: int = 3
    out_dim: int = 1
    layer_norm_eps: float = 1e-5
    output_scale: bool = False
    out_scale_dim: int = 1     # grid resolution (e.g. nt) for output_scale=50*(out_scale_dim**0.3);
                                # CVit decodes one query point per call, so x.shape[1] is always 1
                                # here and can't be used the way FNO/UNet do — pass it explicitly.
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x, var_t, var_x):
        b, _, _, c = x.shape
        x = jax.image.resize(x, (b, *self.grid_size, c), method='linear')

        h, w = x.shape[1:3]
        num_patch = (h // self.patch_size[0], w // self.patch_size[1])

        x = PatchEmbed(
            patch_size=self.patch_size, emb_dim=self.emb_dim,
            dtype=self.dtype)(x)

        x = Encoder(
            patch_size=self.patch_size, num_patch=num_patch,
            emb_dim=self.emb_dim, depth=self.depth, num_heads=self.num_heads,
            mlp_ratio=self.mlp_ratio, out_dim=self.out_dim,
            layer_norm_eps=self.layer_norm_eps, dtype=self.dtype)(x)

        x = Decoder(
            grid_size=self.grid_size, latent_dim=self.latent_dim,
            dec_emb_dim=self.dec_emb_dim, dec_num_heads=self.dec_num_heads,
            dec_depth=self.dec_depth, num_mlp_layers=self.num_mlp_layers,
            mlp_ratio=self.mlp_ratio, out_dim=self.out_dim,
            layer_norm_eps=self.layer_norm_eps, dtype=self.dtype)(x, var_t, var_x)

        if self.output_scale:
            x = x / (50.0 * (self.out_scale_dim ** 0.3))

        return jnp.squeeze(x)  # scalar


# ---------------------------------------------------------------------------
# CVitAdapter  —  unified (B, H, W, C) → (B, H, W, 1) interface
# ---------------------------------------------------------------------------

class CVitAdapter:
    """
    Wraps CVit so it exposes the same interface as FNO2d / FourierUNet:

        adapter.init(rng, dummy_x)      →  variables dict
        adapter.apply(variables, u_s)   →  (B, H, W, 1)

    Internally vmaps CVit over a pre-built coordinate grid.

    Args:
        model : CVit instance.
        xs    : (nx,) array — query coordinates along dim-0.
                Use linspace(..., endpoint=False) for periodic axes,
                linspace(..., endpoint=True)  for Dirichlet / temporal axes.
        ys    : (ny,) array — query coordinates along dim-1, same rule.

    Examples::

        # Poisson  — periodic BCs on [0,1]^2
        xs = jnp.linspace(0, 1, nx, endpoint=False)
        ys = jnp.linspace(0, 1, ny, endpoint=False)

        # Darcy    — Dirichlet BCs on [0,1]^2
        xs = jnp.linspace(0, 1, nx, endpoint=True)
        ys = jnp.linspace(0, 1, ny, endpoint=True)

        # KS       — t ∈ [0, T] (not periodic) × x ∈ [0, 2π] (periodic)
        xs = jnp.linspace(0, T, nt, endpoint=True)
        ys = jnp.linspace(0, 2*jnp.pi, nx, endpoint=False)
    """
    def __init__(self, model: CVit, xs: jnp.ndarray, ys: jnp.ndarray):
        self.model = model
        self.nx = len(xs)
        self.ny = len(ys)
        XX, YY = jnp.meshgrid(xs, ys, indexing='ij')
        self.coords = jnp.stack([XX.ravel(), YY.ravel()], axis=-1)  # (nx*ny, 2)

    def init(self, rng, dummy_x):
        """dummy_x: (1, H, W, 1) — no grid channels."""
        return self.model.init(rng, dummy_x, 1.0, 1.0)

    def apply(self, variables, u_s):
        """
        Args:
            variables : dict returned by self.init
            u_s       : (B, H, W, C)
        Returns:
            (B, H, W, 1) float32
        """
        B = u_s.shape[0]
        # B=1 always; vmap over N=nx*ny query points gives shape (N,)
        u = vmap(self.model.apply, in_axes=(None, None, 0, 0))(
            variables, u_s, self.coords[:, 0], self.coords[:, 1])
        return u.reshape(B, self.nx, self.ny, 1)
