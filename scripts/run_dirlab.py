import argparse
import copy
import random
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from inrdir import configs
from inrdir.trainer import DirINR
from inrdir.utils import (
    compute_landmark_distance,
    compute_tre_dense_dvf,
    inr_to_dense_dvf,
    load_and_crop_full_dirlab,
    pixel_coords_to_norm,
    save_config,
)


def _pad_dvf_to_full(
    dvf_crop: np.ndarray,
    bbox: tuple[slice, slice, slice] | None,
    full_shape: tuple[int, int, int],
) -> np.ndarray:
    if bbox is None:
        return dvf_crop
    full_dvf = np.zeros(full_shape + (3,), dtype=dvf_crop.dtype)
    full_dvf[bbox] = dvf_crop
    return full_dvf


def _save_dvf(
    dvf_vox: np.ndarray,
    image_spacing: tuple[float, float, float],
    output_path: Path,
) -> None:
    dvf_sitk = sitk.GetImageFromArray(np.swapaxes(dvf_vox, 0, 2), isVector=True)
    dvf_sitk.SetSpacing(tuple(image_spacing))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(dvf_sitk, str(output_path))


def _save_training_plot(
    loss_history: list[float],
    lr_history: list[float],
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = np.arange(1, len(loss_history) + 1)
    fig, ax_loss = plt.subplots(figsize=(8, 4))
    ax_loss.plot(steps, loss_history, color="tab:blue", label="Loss")
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("Loss", color="tab:blue")
    ax_loss.tick_params(axis="y", labelcolor="tab:blue")

    ax_lr = ax_loss.twinx()
    ax_lr.plot(steps, lr_history, color="tab:orange", label="Learning rate")
    ax_lr.set_ylabel("Learning rate", color="tab:orange")
    ax_lr.tick_params(axis="y", labelcolor="tab:orange")

    lines = ax_loss.get_lines() + ax_lr.get_lines()
    labels = [line.get_label() for line in lines]
    ax_loss.legend(lines, labels, loc="best")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _log_tre(
    label: str,
    moving_landmarks: np.ndarray,
    fixed_landmarks: np.ndarray,
    image_spacing: tuple[float, float, float],
    vector_field_chw: np.ndarray | None = None,
) -> str:
    tre, _ = compute_tre_dense_dvf(
        moving_landmarks=moving_landmarks,
        fixed_landmarks=fixed_landmarks,
        vector_field=vector_field_chw,
        image_spacing=image_spacing,
        snap_to_voxel=True,
    )
    tre_mean = float(np.mean(tre))
    tre_std = float(np.std(tre))
    line = f"{label} mean={tre_mean:.4f} mm std={tre_std:.4f} mm"
    print(line)
    return line


def _log_tre_inr(
    label: str,
    moving_landmarks: np.ndarray,
    fixed_landmarks: np.ndarray,
    image_shape: tuple[int, int, int],
    image_spacing: tuple[float, float, float],
    model: torch.nn.Module,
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

    was_training = model.training
    model.eval()
    with torch.no_grad():
        predicted_landmarks = fixed_landmarks_norm + model(fixed_landmarks_norm)
    if was_training:
        model.train()

    tre_mean, tre_std = compute_landmark_distance(
        predicted_landmarks=predicted_landmarks,
        gt_landmarks=moving_landmarks_norm,
        img_shape=image_shape,
        img_spacing=image_spacing,
        snap_to_voxel=True,
    )
    line = (
        f"{label} mean={float(tre_mean):.4f} mm std={float(tre_std):.4f} mm"
    )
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
    parser.add_argument("--case", type=int, required=True)
    parser.add_argument(
        "--config", type=str, default="dual", choices=["single", "dual"]
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["4dct", "copdgene"],
        default="4dct",
    )
    parser.add_argument("--output-folder", type=str, default=None)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Converted DIR-Lab root for the selected dataset.",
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
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cfg = copy.deepcopy(configs.CONFIGS[args.config])
    cfg_paths = cfg["paths"]
    data_root = _resolve_data_root(
        cfg_paths=cfg_paths,
        dataset=args.dataset,
        data_root=args.data_root,
        path_4dct=args.path_4dct,
        copdgene_path=args.copdgene_path,
    )

    fixed_phase = int(cfg["fixed_phase"])
    moving_phase = int(cfg["moving_phase"])

    case_folder = data_root / f"case_{args.case:02d}"
    data = load_and_crop_full_dirlab(
        case_folder,
        fixed_phase=fixed_phase,
        moving_phase=moving_phase,
        crop=True,
    )

    images = data["images"]
    lung_classes_masks = data["lung_classes_masks"]
    image_spacing = data["image_spacing"]
    bbox = data["bbox"]
    original_shape = data["original_shape"]
    extreme_landmarks = data["extreme_landmarks"]

    print(
        f"Dataset={args.dataset} | Case {args.case:02d} | "
        f"fixed phase={fixed_phase} | moving phase={moving_phase}"
    )
    print(
        f"Cropped shape={images['fixed'].shape} | original_shape={original_shape} | bbox={bbox}"
    )

    if args.output_folder is None:
        output_dir = case_folder / f"DVF_{args.config}"
    else:
        output_dir = Path(args.output_folder)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    tre_log_path = output_dir / "tre_scores.txt"
    print(f"Using DirINR preset: {args.config}")
    dir_inr = DirINR(config=cfg)

    print(f"Registering phase {moving_phase:02d} -> {fixed_phase:02d}")

    start_tre_line = _log_tre(
        label="START TRE(extreme)",
        moving_landmarks=extreme_landmarks["moving"],
        fixed_landmarks=extreme_landmarks["fixed"],
        image_spacing=image_spacing,
        vector_field_chw=None,
    )
    with tre_log_path.open("w") as tre_log:
        tre_log.write(f"{start_tre_line}\n")

    training_result = dir_inr.register(
        fixed_image=images["fixed"],
        moving_image=images["moving"],
        fixed_lung_classes_mask=lung_classes_masks["fixed"],
        moving_lung_classes_mask=lung_classes_masks["moving"],
        image_spacing=image_spacing,
        device=args.device,
    )
    model = training_result["model"]
    loss_history = training_result["loss_history"]
    lr_history = training_result["lr_history"]
    training_plot_path = output_dir / "training.png"
    _save_training_plot(loss_history, lr_history, training_plot_path)
    dense_dvf = inr_to_dense_dvf(
        model=model,
        image_shape=images["fixed"].shape,
        device=args.device,
    )

    dvf_full_fwd = _pad_dvf_to_full(
        dvf_crop=dense_dvf,
        bbox=bbox,
        full_shape=original_shape,
    )

    out_path = output_dir / "dirinr_dvf.nii.gz"
    _save_dvf(
        dvf_vox=dvf_full_fwd,
        image_spacing=image_spacing,
        output_path=out_path,
    )

    inr_dvf_path = output_dir / "inr_dvf.pth"
    torch.save(
        {key: value.detach().cpu() for key, value in model.state_dict().items()},
        inr_dvf_path,
    )
    model_cfg_path = output_dir / "inr_dvf_config.yaml"
    model_cfg = copy.deepcopy(cfg)
    model_cfg["model"]["fine_branch_is_active"] = bool(model.fine_branch_is_active)
    model_cfg["export"] = {
        "dataset": args.dataset,
        "case": int(args.case),
        "fixed_phase": fixed_phase,
        "moving_phase": moving_phase,
        "seed": int(args.seed),
    }
    save_config(model_cfg_path, model_cfg)

    print(f"Saved dense DVF: {out_path}")
    print(f"Saved INR model parameters: {inr_dvf_path}")
    print(f"Saved INR model config: {model_cfg_path}")
    print(f"Saved training plot: {training_plot_path}")

    inr_tre_line = _log_tre_inr(
        label="TRE(extreme, INR)",
        moving_landmarks=extreme_landmarks["moving"],
        fixed_landmarks=extreme_landmarks["fixed"],
        image_shape=images["fixed"].shape,
        image_spacing=image_spacing,
        model=model,
    )
    dense_vector_field_chw = np.moveaxis(dense_dvf, -1, 0)
    dense_tre_line = _log_tre(
        label="TRE(extreme, dense)",
        moving_landmarks=extreme_landmarks["moving"],
        fixed_landmarks=extreme_landmarks["fixed"],
        image_spacing=image_spacing,
        vector_field_chw=dense_vector_field_chw,
    )
    with tre_log_path.open("a") as tre_log:
        tre_log.write(f"{inr_tre_line}\n")
        tre_log.write(f"{dense_tre_line}\n")


if __name__ == "__main__":
    main()
