import torch
import torch.nn.functional as F


def compute_jacobian_and_laplacian(coords, output, add_identity=False):
    N = output.shape[0]
    device = output.device
    dtype = output.dtype

    # Initialize Jacobian matrix and Laplacian
    jacobian = torch.zeros(N, 3, 3, device=device, dtype=dtype)
    laplacian = torch.zeros(N, 3, device=device, dtype=dtype)

    # Compute first and second derivatives
    for j in range(3):  # For each output dimension (u, v, w)
        # First derivatives: ∇output_j = [∂output_j/∂x, ∂output_j/∂y, ∂output_j/∂z]
        grad_j = torch.autograd.grad(
            output[:, j],
            coords,
            grad_outputs=torch.ones(N, device=device, dtype=dtype),
            create_graph=True,
            retain_graph=True,
        )[0]  # (N, 3)

        # Store in Jacobian
        jacobian[:, j, :] = grad_j

        # Second derivatives for Laplacian: Δoutput_j = ∂²/∂x² + ∂²/∂y² + ∂²/∂z²
        for k in range(3):  # For each spatial dimension
            second_deriv = torch.autograd.grad(
                grad_j[:, k],
                coords,
                grad_outputs=torch.ones(N, device=device, dtype=dtype),
                create_graph=True,
                retain_graph=True,
            )[0][:, k]  # Only diagonal: ∂²output_j/∂x_k²

            laplacian[:, j] += second_deriv

    # Add identity if computing deformation gradient (F = I + J)
    if add_identity:
        jacobian[:, 0, 0] += 1.0
        jacobian[:, 1, 1] += 1.0
        jacobian[:, 2, 2] += 1.0

    # Compute determinant using the rule of Sarrus (for 3x3)
    det_J = (
        jacobian[:, 0, 0]
        * (
            jacobian[:, 1, 1] * jacobian[:, 2, 2]
            - jacobian[:, 1, 2] * jacobian[:, 2, 1]
        )
        - jacobian[:, 0, 1]
        * (
            jacobian[:, 1, 0] * jacobian[:, 2, 2]
            - jacobian[:, 1, 2] * jacobian[:, 2, 0]
        )
        + jacobian[:, 0, 2]
        * (
            jacobian[:, 1, 0] * jacobian[:, 2, 1]
            - jacobian[:, 1, 1] * jacobian[:, 2, 0]
        )
    )

    return det_J, laplacian


class DetJLaplacianLoss(torch.nn.Module):
    def __init__(self, detj_weight, laplace_weight):
        super().__init__()
        self.detj_weight = detj_weight
        self.laplace_weight = laplace_weight

    def forward(self, input_coords, output):
        detJ, laplacian = compute_jacobian_and_laplacian(
            input_coords, output, add_identity=True
        )
        detj_loss = F.relu(-detJ).mean()
        lap_loss = (laplacian**2).mean()
        return self.detj_weight * detj_loss + self.laplace_weight * lap_loss


class MaskLoss(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, pred_classes, true_classes):
        if self.weight == 0:
            return pred_classes.new_tensor(0.0)

        if pred_classes.shape != true_classes.shape:
            raise ValueError(
                "pred_classes and true_classes must have the same shape, "
                f"got {tuple(pred_classes.shape)} and {tuple(true_classes.shape)}"
            )
        if pred_classes.ndim == 1:
            pred_classes = pred_classes.unsqueeze(0)
            true_classes = true_classes.unsqueeze(0)
        if pred_classes.ndim != 2:
            raise ValueError(
                "MaskLoss expects class channels arranged as (C, N), "
                f"but got shape {tuple(pred_classes.shape)}"
            )

        per_channel_loss = F.mse_loss(
            pred_classes,
            true_classes,
            reduction="none",
        ).mean(dim=1)
        return self.weight * per_channel_loss.sum()
