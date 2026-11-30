import os

import ml_collections


_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def get_config(mode='sd'):
    config = ml_collections.ConfigDict()

    config.seed = 42

    config.wandb = ml_collections.ConfigDict()
    config.wandb.project = 'sd_pinn_darcy'
    config.wandb.name = f'darcy_cvit_{mode}'

    # Data
    config.data_path = os.path.join(_ROOT, 'data', 'darcy2d_s64.pt')

    # Grid
    config.nx = 128
    config.ny = 128
    # CVit takes (B, H, W, 1) — field only, no grid channels
    config.x_dim = [1, config.nx, config.ny, 1]
    config.use_grid_coords = False

    # Training loop
    config.T = 40
    config.K = 2000
    config.lambda_u = 1e-2

    # Sigma schedule
    config.sigma_min = 0.0
    config.sigma_max = 1e-4

    # Optimiser — warmup + exponential decay
    config.lr = ml_collections.ConfigDict()
    config.lr.init_value = 0.0
    config.lr.peak_value = 1e-3
    config.lr.end_value = 1e-6
    config.lr.warmup_steps = 5000
    config.lr.transition_steps = 5000
    config.lr.decay_rate = 0.8
    config.optim = ml_collections.ConfigDict()
    config.optim.weight_decay = 1e-5
    config.optim.clip_norm = 1.0

    # CVitAdapter coordinate grid — Dirichlet BC on [0,1]^2, include endpoints
    config.cvit_dim0 = ml_collections.ConfigDict()
    config.cvit_dim0.start = 0.0
    config.cvit_dim0.end = 1.0
    config.cvit_dim0.n = config.nx
    config.cvit_dim0.endpoint = True

    config.cvit_dim1 = ml_collections.ConfigDict()
    config.cvit_dim1.start = 0.0
    config.cvit_dim1.end = 1.0
    config.cvit_dim1.n = config.ny
    config.cvit_dim1.endpoint = True

    # Model — patch_size=(4,4), grid_size=(64,64): 128/4=32 patches per dim
    config.model = ml_collections.ConfigDict()
    config.model.patch_size = (4, 4)
    config.model.grid_size = (64, 64)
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
    config.model.output_scale = True

    return config
