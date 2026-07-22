import copy
from pathlib import Path


BASE_DIR = Path("")
MNT_DIR = Path("")


DEFAULT_CONFIG = {
    "fixed_phase": 0,
    "moving_phase": 5,
    "data": {
        "mask_sampling": "lung",
        "sampler": "continuous",
        "dense_points_per_batch": 30000,
    },
    "training": {
        "batch_size": 1,
        "shuffle": True,
        "total_steps": 1500,
        "blur_sigmas": [0.0],
        "fine_start_stage": 0,
        "lr": 0.001,
        "end_lr": 0.00001,
    },
    "model": {
        "is_dual": False,
        "layers": [3, 256, 256, 256, 3],
        "omega_0": 30,
        "coarse_omega0": 10,
    },
    "scheduler": {
        "type": "cosine",
        "warmup_steps": 20,
    },
    "loss": {
        "data_loss": "ncc_per_batch",
        "laplace_weight": 0.01,
        "jacobian_weight": 0.01,
        "mask_weight": 0.1,
        "fine_reg_scale": 0.1,
    },
    "paths": {
        "4dct_path": MNT_DIR / "dirlab/converted/test",
        "copdgene_path": MNT_DIR / "dirlab_copdgene/converted",
        "run_folder": BASE_DIR / "runs",
        "experiment_name": "dir_inr",
    },
}

SINGLE_CONFIG = copy.deepcopy(DEFAULT_CONFIG)
SINGLE_CONFIG["model"]["is_dual"] = False
SINGLE_CONFIG["training"]["total_steps"] = 3000
SINGLE_CONFIG["training"]["blur_sigmas"] = [0.0]
SINGLE_CONFIG["training"]["fine_start_stage"] = 0

DUAL_CONFIG = copy.deepcopy(DEFAULT_CONFIG)
DUAL_CONFIG["model"]["is_dual"] = True
DUAL_CONFIG["model"]["coarse_omega0"] = 10
DUAL_CONFIG["model"]["fine_omega0"] = 30
DUAL_CONFIG["model"]["layers"] = [3, 256, 256, 3]
DUAL_CONFIG["training"]["total_steps"] = 3000
DUAL_CONFIG["training"]["blur_sigmas"] = [4.0, 2.0, 0.0]
DUAL_CONFIG["training"]["fine_start_stage"] = 1

CONFIGS = {
    "single": SINGLE_CONFIG,
    "dual": DUAL_CONFIG,
}
