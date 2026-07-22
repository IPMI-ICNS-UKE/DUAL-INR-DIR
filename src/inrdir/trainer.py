from __future__ import annotations


import numpy as np
import torch
from tqdm import tqdm
from monai.optimizers.lr_scheduler import WarmupCosineSchedule

from inrdir.model import Siren
from inrdir.ncc import lncc
from inrdir.regularizers import DetJLaplacianLoss, MaskLoss
from inrdir.scheduler import ConvergenceChecker
from inrdir.utils import (
    gaussian_blur_3d,
    get_interpolation_coords,
    trilinear_interpolation,
)


class DirINR:
    def __init__(self, config: dict | None = None):
        self.config = config
        self.is_dual = config["model"]["is_dual"]
        self._cached_mask_indices = None

    def register(
        self,
        fixed_image: np.ndarray,
        moving_image: np.ndarray,
        fixed_lung_classes_mask: np.ndarray,
        moving_lung_classes_mask: np.ndarray,
        image_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
        device: str | int = "cuda",
    ) -> dict[str, torch.nn.Module | list[float]]:
        cfg = self.config or {}
        self._cached_mask_indices = {}

        data_loss_fn = lncc
        spatial_reg_function = DetJLaplacianLoss(
            detj_weight=cfg["loss"]["jacobian_weight"],
            laplace_weight=cfg["loss"]["laplace_weight"],
        )
        mask_loss_function = MaskLoss(weight=cfg["loss"]["mask_weight"])

        if isinstance(device, int):
            device_t = torch.device(f"cuda:{device}")
        else:
            device_t = torch.device(device)

        model = self._build_model(cfg).to(device_t)
        training_cfg = cfg.get("training", {})
        optimizer_cfg = cfg.get("optimizer", {})
        lr = float(optimizer_cfg.get("lr", training_cfg.get("lr", 1e-3)))
        end_lr = float(optimizer_cfg.get("end_lr", training_cfg.get("end_lr", lr)))
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
        )

        fixed_image_t = torch.from_numpy(fixed_image).to(device_t, dtype=torch.float32)
        moving_image_t = torch.from_numpy(moving_image).to(
            device_t, dtype=torch.float32
        )

        fixed_lung_classes_mask_t = torch.from_numpy(
            fixed_lung_classes_mask.astype(np.float32)
        ).to(device_t)
        moving_lung_classes_mask_t = torch.from_numpy(
            moving_lung_classes_mask.astype(np.float32)
        ).to(device_t)
        if fixed_lung_classes_mask_t.ndim != 4 or moving_lung_classes_mask_t.ndim != 4:
            raise ValueError(
                "Expected lung class masks with shape (C, D, H, W), "
                f"got {tuple(fixed_lung_classes_mask_t.shape)} and "
                f"{tuple(moving_lung_classes_mask_t.shape)}"
            )
        if fixed_lung_classes_mask_t.shape != moving_lung_classes_mask_t.shape:
            raise ValueError(
                "Fixed and moving lung class masks must have the same shape, "
                f"got {tuple(fixed_lung_classes_mask_t.shape)} and "
                f"{tuple(moving_lung_classes_mask_t.shape)}"
            )
        sampling_mask_t = torch.any(fixed_lung_classes_mask_t > 0.5, dim=0).to(
            dtype=torch.float32
        )

        blur_sigmas = self._resolve_blur_sigmas(cfg)
        total_steps = int(cfg["training"]["total_steps"])
        convergence_checker = ConvergenceChecker(
            patience=int(cfg["training"].get("blur_convergence_patience", 50)),
            threshold=float(cfg["training"].get("blur_convergence_threshold", 0.005)),
            threshold_mode=str(
                cfg["training"].get("blur_convergence_threshold_mode", "rel")
            ),
        )
        scheduler_type = str(cfg["scheduler"].get("type", "cosine")).lower()
        reset_scheduler_on_blur_change = bool(
            cfg["scheduler"].get("reset_on_blur_change", True)
        )
        fine_start_stage = int(cfg["training"].get("fine_start_stage", 1))
        fine_start_stage = min(max(fine_start_stage, 0), len(blur_sigmas) - 1)

        i_stage = 0
        sigma = float(blur_sigmas[i_stage])
        fixed_stage, moving_stage = self._get_blurred_images(
            fixed_image=fixed_image_t,
            moving_image=moving_image_t,
            sigma=sigma,
        )
        scheduler = self._build_scheduler(
            optimizer=optimizer,
            scheduler_type=scheduler_type,
            warmup_steps=int(cfg["scheduler"]["warmup_steps"]),
            n_steps_stage=total_steps,
            end_lr=end_lr,
        )

        progress = tqdm(
            range(total_steps),
            desc=(
                f"DirINR stage {i_stage + 1}/{len(blur_sigmas)} "
                f"(sigma={float(sigma):.2f})"
            ),
            unit="step",
        )
        loss_history: list[float] = []
        lr_history: list[float] = []
        for i_step in progress:
            if self.is_dual and i_stage >= fine_start_stage:
                if not model.fine_branch_is_active:
                    model.turn_on_fine_branch()

            optimizer.zero_grad(None)

            dense_coords = self._sample_dense_batch(
                sampling_mask=sampling_mask_t,
                image_shape=fixed_image_t.shape,
                sampler=cfg["data"]["sampler"],
                n_points=cfg["data"]["dense_points_per_batch"],
                device=device_t,
                cache_key="joint",
            ).requires_grad_(True)

            coarse, fine, total = self._predict_displacement(
                model=model,
                coords=dense_coords,
            )

            new_coords = dense_coords + total

            input_voxels = get_interpolation_coords(dense_coords, fixed_image_t.shape)
            new_voxels = get_interpolation_coords(new_coords, fixed_image_t.shape)

            fixed = trilinear_interpolation(fixed_stage, *input_voxels)
            moving_warped = trilinear_interpolation(moving_stage, *new_voxels)
            fixed_mask = trilinear_interpolation(
                fixed_lung_classes_mask_t, *input_voxels
            )
            moving_mask_warped = trilinear_interpolation(
                moving_lung_classes_mask_t, *new_voxels
            )

            loss = data_loss_fn(moving_warped.view(1, -1), fixed.view(1, -1))

            reg_loss = torch.tensor(0.0, device=device_t)
            if cfg["loss"]["jacobian_weight"] > 0 or cfg["loss"]["laplace_weight"] > 0:
                reg_loss = spatial_reg_function(
                    input_coords=dense_coords,
                    output=coarse,
                )

                if fine is not None:
                    reg_loss = reg_loss + float(
                        cfg["loss"]["fine_reg_scale"]
                    ) * spatial_reg_function(
                        input_coords=dense_coords,
                        output=fine,
                    )

                loss = loss + reg_loss

            loss += mask_loss_function(moving_mask_warped, fixed_mask)
            loss_value = float(loss.detach().item())

            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
                if scheduler._step_count >= scheduler.t_total:
                    scheduler = None
            loss_history.append(loss_value)
            lr_history.append(float(optimizer.param_groups[0]["lr"]))

            if (
                sigma > 0
                and i_stage < len(blur_sigmas) - 1
                and convergence_checker.update(loss_value)
            ):
                convergence_checker.reset()
                i_stage += 1
                sigma = float(blur_sigmas[i_stage])
                progress.set_description(
                    f"DirINR stage {i_stage + 1}/{len(blur_sigmas)} "
                    f"(sigma={float(sigma):.2f})"
                )
                fixed_stage, moving_stage = self._get_blurred_images(
                    fixed_image=fixed_image_t,
                    moving_image=moving_image_t,
                    sigma=sigma,
                )
                if reset_scheduler_on_blur_change:
                    remaining_steps = total_steps - (i_step + 1)
                    if remaining_steps <= 0:
                        scheduler = None
                        continue
                    scheduler = self._build_scheduler(
                        optimizer=optimizer,
                        scheduler_type=scheduler_type,
                        warmup_steps=int(cfg["scheduler"]["warmup_steps"]),
                        n_steps_stage=remaining_steps,
                        end_lr=end_lr,
                    )

        return {
            "model": model,
            "loss_history": loss_history,
            "lr_history": lr_history,
        }

    def _predict_displacement(
        self,
        model: torch.nn.Module,
        coords: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if self.is_dual and model.fine_branch_is_active:
            coarse_displ, fine_displ = model(coords)
            total_displ = coarse_displ + fine_displ
            return coarse_displ, fine_displ, total_displ
        coarse_displ = model(coords)
        return coarse_displ, None, coarse_displ

    def _build_model(self, cfg: dict) -> tuple[torch.nn.Module, bool]:
        model_cfg = cfg["model"]
        layers = model_cfg["layers"]
        is_dual = model_cfg["is_dual"]
        omega = model_cfg["omega_0"]

        model = Siren(
            layers=layers,
            omega=omega,
            is_dual=is_dual,
            coarse_omega0=model_cfg.get("coarse_omega0", omega),
            fine_omega0=model_cfg.get("fine_omega0", omega),
            coarse_scale=model_cfg.get("coarse_scale", 0.1),
            fine_scale=model_cfg.get("fine_scale", 0.05),
            fine_branch_is_active=bool(model_cfg.get("fine_branch_is_active", False)),
        )
        return model

    def _resolve_blur_sigmas(self, cfg: dict) -> list[float]:
        training_cfg = cfg.get("training", {})
        if "blur_sigmas" in training_cfg:
            sigmas = [float(s) for s in training_cfg["blur_sigmas"]]
        elif "blur_sigma" in cfg:
            sigma = float(cfg["blur_sigma"])
            sigmas = [sigma, 0.0] if sigma > 0 else [0.0]
        else:
            sigmas = [0.0]

        if not sigmas:
            sigmas = [0.0]
        if any(s < 0 for s in sigmas):
            raise ValueError(f"All blur sigmas must be >= 0, but got {sigmas}")
        if sigmas[-1] != 0.0:
            sigmas.append(0.0)
        return sigmas

    def _build_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler_type: str,
        warmup_steps: int,
        n_steps_stage: int,
        end_lr: float,
    ) -> WarmupCosineSchedule | None:
        if scheduler_type in {"none", ""}:
            return None
        if scheduler_type != "cosine":
            raise ValueError(f"Unsupported scheduler type: {scheduler_type}")
        return self._build_stage_scheduler(
            optimizer=optimizer,
            warmup_steps=warmup_steps,
            n_steps_stage=n_steps_stage,
            end_lr=end_lr,
        )

    def _get_blurred_images(
        self,
        fixed_image: torch.Tensor,
        moving_image: torch.Tensor,
        sigma: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if sigma <= 0:
            return fixed_image, moving_image

        fixed_blurred = gaussian_blur_3d(fixed_image[None, None], sigma)[0, 0]
        moving_blurred = gaussian_blur_3d(moving_image[None, None], sigma)[0, 0]
        return fixed_blurred, moving_blurred

    def _build_stage_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        n_steps_stage: int,
        end_lr: float,
    ) -> WarmupCosineSchedule:
        if n_steps_stage <= 0:
            raise ValueError("n_steps_stage must be > 0 to build a scheduler")
        warmup_steps_stage = min(max(warmup_steps, 0), n_steps_stage)
        return WarmupCosineSchedule(
            optimizer,
            warmup_steps=warmup_steps_stage,
            t_total=n_steps_stage,
            end_lr=end_lr,
        )

    def _sample_dense_batch(
        self,
        sampling_mask: torch.Tensor,
        image_shape: tuple[int, int, int],
        sampler: str,
        n_points: int,
        device: torch.device,
        cache_key: str,
    ) -> torch.Tensor:
        if self._cached_mask_indices is None:
            self._cached_mask_indices = {}
        if cache_key not in self._cached_mask_indices:
            self._cached_mask_indices[cache_key] = torch.nonzero(
                sampling_mask > 0, as_tuple=False
            )
        mask_indices = self._cached_mask_indices[cache_key]

        if mask_indices.numel() == 0:
            coords = torch.rand((n_points, 3), device=device) * 2 - 1
        else:
            idx = torch.randint(0, mask_indices.shape[0], (n_points,), device=device)
            vox = mask_indices[idx].float()
            if sampler == "continuous":
                vox = vox + (torch.rand_like(vox) - 0.5)
            dx, dy, dz = image_shape
            coords = torch.empty_like(vox)
            coords[:, 0] = (vox[:, 0] / (dx - 1)) * 2 - 1
            coords[:, 1] = (vox[:, 1] / (dy - 1)) * 2 - 1
            coords[:, 2] = (vox[:, 2] / (dz - 1)) * 2 - 1

        return coords
