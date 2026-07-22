import argparse
from pathlib import Path

import torch

from inrdir.model import Siren
from inrdir.utils import (
    compute_landmark_distance,
    load_and_crop_full_dirlab,
    load_config,
    pixel_coords_to_norm,
)


def _build_model_from_config(cfg: dict) -> Siren:
    model_cfg = cfg["model"]
    omega = model_cfg["omega_0"]
    return Siren(
        layers=model_cfg["layers"],
        omega=omega,
        is_dual=bool(model_cfg["is_dual"]),
        coarse_omega0=model_cfg.get("coarse_omega0", omega),
        fine_omega0=model_cfg.get("fine_omega0", omega),
        coarse_scale=model_cfg.get("coarse_scale", 0.5),
        fine_scale=model_cfg.get("fine_scale", 0.1),
        fine_branch_is_active=bool(model_cfg.get("fine_branch_is_active", False)),
    )


def _log_tre_inr(
    moving_landmarks,
    fixed_landmarks,
    image_shape,
    image_spacing,
    model,
) -> str:
    model_device = next(model.parameters()).device
    fixed_landmarks_t = torch.from_numpy(fixed_landmarks).to(
        device=model_device, dtype=torch.float32
    )
    moving_landmarks_t = torch.from_numpy(moving_landmarks).to(
        device=model_device, dtype=torch.float32
    )

    fixed_landmarks_norm = pixel_coords_to_norm(fixed_landmarks_t, image_shape)
    moving_landmarks_norm = pixel_coords_to_norm(moving_landmarks_t, image_shape)

    model.eval()
    with torch.no_grad():
        predicted_landmarks = fixed_landmarks_norm + model(fixed_landmarks_norm)

    tre_mean, tre_std = compute_landmark_distance(
        predicted_landmarks=predicted_landmarks,
        gt_landmarks=moving_landmarks_norm,
        img_shape=image_shape,
        img_spacing=image_spacing,
        snap_to_voxel=True,
    )
    line = f"TRE(extreme, INR) mean={float(tre_mean):.4f} mm std={float(tre_std):.4f} mm"
    print(line)
    return line


def _dataset_path_key(dataset: str) -> str:
    if dataset == "4dct":
        return "4dct_path"
    if dataset == "copdgene":
        return "copdgene_path"
    raise ValueError(f"Unsupported dataset: {dataset}")


def _resolve_data_root(
    cfg_paths: dict,
    dataset: str,
    data_root: Path | None,
    path_4dct: Path | None,
    copdgene_path: Path | None,
) -> Path:
    if path_4dct is not None:
        cfg_paths["4dct_path"] = path_4dct
    if copdgene_path is not None:
        cfg_paths["copdgene_path"] = copdgene_path

    dataset_key = _dataset_path_key(dataset)
    if data_root is not None:
        cfg_paths[dataset_key] = data_root

    resolved = cfg_paths.get(dataset_key)
    if resolved is None:
        raise KeyError(f"Dataset path for {dataset!r} is not configured")
    return Path(resolved)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-config", type=str, required=True)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Converted DIR-Lab root for the dataset saved in the model config.",
    )
    parser.add_argument(
        "--4dct-path",
        dest="path_4dct",
        type=Path,
        default=None,
        help="Converted DIR-Lab 4DCT root.",
    )
    parser.add_argument(
        "--copdgene-path",
        type=Path,
        default=None,
        help="Converted DIR-Lab COPDGene root.",
    )
    parser.add_argument("--device", type=str, default="cpu")

    args = parser.parse_args()

    cfg = load_config(args.model_config)
    export_cfg = cfg.get("export", {})

    dataset = export_cfg.get("dataset")
    if dataset is None:
        raise ValueError("Model config must contain export.dataset")

    case = export_cfg.get("case")
    if case is None:
        raise ValueError("Model config must contain export.case")

    if args.device.isdigit():
        device_t = torch.device(f"cuda:{args.device}")
    else:
        device_t = torch.device(args.device)

    cfg_paths = cfg["paths"]
    data_root = _resolve_data_root(
        cfg_paths=cfg_paths,
        dataset=dataset,
        data_root=args.data_root,
        path_4dct=args.path_4dct,
        copdgene_path=args.copdgene_path,
    )

    fixed_phase = int(cfg["fixed_phase"])
    moving_phase = int(cfg["moving_phase"])
    case_folder = Path(data_root) / f"case_{int(case):02d}"
    data = load_and_crop_full_dirlab(
        case_folder,
        fixed_phase=fixed_phase,
        moving_phase=moving_phase,
        crop=True,
    )

    model = _build_model_from_config(cfg).to(device_t)
    state_dict = torch.load(args.model_path, map_location=device_t)
    model.load_state_dict(state_dict)

    line = _log_tre_inr(
        moving_landmarks=data["extreme_landmarks"]["moving"],
        fixed_landmarks=data["extreme_landmarks"]["fixed"],
        image_shape=data["images"]["fixed"].shape,
        image_spacing=data["image_spacing"],
        model=model,
    )

    output_path = Path(args.model_path).with_name("eval_tre_scores.txt")
    output_path.write_text(f"{line}\n")


if __name__ == "__main__":
    main()
