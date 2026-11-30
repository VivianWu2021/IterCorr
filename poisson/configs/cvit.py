import ml_collections


def get_config(mode):
    """
    Config for Poisson + CViT.

    Args:
        mode: 'sd' | 'sd_no_noise' | 'baseline'
    """
    config = ml_collections.ConfigDict()

    config.seed = 42

    config.wandb = ml_collections.ConfigDict()
    config.wandb.project = 'sd_pinn_poisson'
    config.wandb.name = f'poisson_cvit_{mode}'

    # Grid
    config.nx = 128
    config.ny = 128
    # CViT takes (B, H, W, 1) — field only, no grid channels appended
    config.x_dim = [1, config.nx, config.ny, 1]
    config.use_grid_coords = False

    # Training loop
    config.T = 40
    config.K = 2000
    config.lambda_u = 1e-2

    # Sigma schedule
    config.sigma_min = 0.0
    config.sigma_max = 1e-4

    # Optimiser — warmup + exponential decay (CViT-specific)
    config.lr = ml_collections.ConfigDict()
    config.lr.init_value = 0.0
    config.lr.peak_value = 1e-3
    config.lr.end_value = 1e-5
    config.lr.warmup_steps = 5000
    config.lr.transition_steps = 5000
    config.lr.decay_rate = 0.9
    config.optim = ml_collections.ConfigDict()
    config.optim.weight_decay = 1e-5
    config.optim.clip_norm = 1.0

    # Query coordinate grid for CVitAdapter
    # Poisson is periodic on [0,1]^2 — exclude right endpoint on both axes
    config.cvit_dim0 = ml_collections.ConfigDict()
    config.cvit_dim0.start = 0.0
    config.cvit_dim0.end = 1.0
    config.cvit_dim0.n = config.nx
    config.cvit_dim0.endpoint = False  # periodic

    config.cvit_dim1 = ml_collections.ConfigDict()
    config.cvit_dim1.start = 0.0
    config.cvit_dim1.end = 1.0
    config.cvit_dim1.n = config.ny
    config.cvit_dim1.endpoint = False  # periodic

    # Model
    config.model = ml_collections.ConfigDict()
    config.model.patch_size = (8, 8)
    config.model.grid_size = (128, 128)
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

    return config
