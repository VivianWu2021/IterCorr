import jax.numpy as jnp
import ml_collections


def get_config(mode='sd'):
    """Config for KS equation + CViT with curriculum learning."""
    config = ml_collections.ConfigDict()

    config.seed = 42

    config.wandb = ml_collections.ConfigDict()
    config.wandb.project = 'sd_pinn_ks_new'
    config.wandb.name_coarse = f'ks_cvit_coarse_{mode}'
    config.wandb.name_fine = f'ks_cvit_fine_{mode}'

    # PDE parameters
    config.alpha = 100.0 / 16.0
    config.beta = 100.0 / (16.0 ** 2)
    config.gamma = 100.0 / (16.0 ** 4)
    config.x0 = 0.0
    config.x1 = 2.0 * float(jnp.pi)
    config.t_interval = 0.05

    config.n_windows = 16

    # Grid
    config.nt = 51
    config.nx_coarse = 128
    config.nx_fine = 256
    config.nx_full = 1024
    config.nt_full = 401

    # CVit takes (B, H, W, 1) — field only, no grid channels
    config.x_dim_coarse = [1, config.nt, config.nx_coarse, 1]
    config.x_dim_fine   = [1, config.nt, config.nx_fine,   1]

    # Sigma schedule
    config.T = 32
    config.K = 1000 # 2000
    config.sigma_min = 0.0
    config.sigma_max = 1e-5

    # Optimiser — warmup + exponential decay (CVit-specific)
    config.lr = ml_collections.ConfigDict()
    config.lr.init_value = 0.0
    config.lr.peak_value = 3e-4 # 1e-3
    config.lr.end_value = 1e-6
    config.lr.warmup_steps = 8000  # 16000, 5000
    config.lr.transition_steps = 4000 # 8000
    config.lr.decay_rate = 0.85 # 0.95, 0.9
    config.optim = ml_collections.ConfigDict()
    config.optim.weight_decay = 0.0
    config.optim.clip_norm = 1.0

    # ScalePINN
    config.use_scale_pinn = True
    config.tau_sc = 10.0
    config.tau_alpha = 1.0
    config.gamma_sc = float(config.beta)

    # Model — grid_size=(64,128) matches patch_size=(4,8): 64/4=16, 128/8=16 patches
    config.model = ml_collections.ConfigDict()
    config.model.patch_size = (4, 8)
    config.model.grid_size = (64, 128)
    config.model.latent_dim = 256
    config.model.emb_dim = 192
    config.model.depth = 6
    config.model.num_heads = 12
    config.model.dec_emb_dim = 512
    config.model.dec_num_heads = 8
    config.model.dec_depth = 1
    config.model.num_mlp_layers = 2
    config.model.mlp_ratio = 3
    config.model.out_dim = 1
    
    # for sd
    config.model.output_scale = True

    return config
