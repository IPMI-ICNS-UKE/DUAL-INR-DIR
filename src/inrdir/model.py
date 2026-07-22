import numpy as np
import torch
from torch import nn


class SineLayer(nn.Module):
    """SIREN layer with sine activation."""

    def __init__(
        self, in_features, out_features, bias=True, is_first=False, omega_0=30
    ):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 1 / self.in_features)
            else:
                bound = np.sqrt(6 / self.in_features) / self.omega_0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


def init_siren_output_layer(layer, hidden_features, omega):
    """Final linear output layer initialization for SIREN."""
    with torch.no_grad():
        bound = np.sqrt(6 / hidden_features) / omega
        layer.weight.uniform_(-bound, bound)
        if layer.bias is not None:
            layer.bias.zero_()


def build_siren_branch(layers, omega):
    if len(layers) < 2:
        raise ValueError(
            f"SIREN branch requires at least input and output features, got {layers}"
        )

    branch_layers = []
    for i in range(len(layers) - 2):
        branch_layers.append(
            SineLayer(
                layers[i],
                layers[i + 1],
                is_first=i == 0,
                omega_0=omega,
            )
        )

    output_layer = nn.Linear(layers[-2], layers[-1])
    init_siren_output_layer(output_layer, layers[-2], omega=omega)
    branch_layers.append(output_layer)
    return nn.Sequential(*branch_layers)


class Siren(nn.Module):
    def __init__(
        self,
        layers,
        omega=30,
        is_dual=False,
        coarse_omega0=None,
        fine_omega0=None,
        coarse_scale=0.1,
        fine_scale=0.05,
        fine_branch_is_active=False,
    ):
        super().__init__()
        self.is_dual = bool(is_dual)
        coarse_omega = coarse_omega0 if coarse_omega0 is not None else omega
        fine_omega = fine_omega0 if fine_omega0 is not None else omega

        self.coarse_branch = build_siren_branch(layers=layers, omega=coarse_omega)
        self.coarse_is_frozen = False

        if self.is_dual:
            self.fine_branch = build_siren_branch(layers=layers, omega=fine_omega)
            self.coarse_scale = nn.Parameter(torch.tensor(float(coarse_scale)))
            self.fine_scale = nn.Parameter(torch.tensor(float(fine_scale)))
        else:
            self.fine_branch = None
            self.register_buffer("coarse_scale", torch.tensor(1.0))
            self.register_buffer("fine_scale", torch.tensor(0.0))

        self.fine_branch_is_active = bool(self.is_dual and fine_branch_is_active)

    def turn_on_fine_branch(self):
        if not self.is_dual or self.fine_branch is None:
            raise ValueError("turn_on_fine_branch is only available for dual SIREN")
        self.fine_branch_is_active = True
        with torch.no_grad():
            self.fine_scale.copy_(self.coarse_scale.detach() * 0.1)

    def freeze_coarse_branch(self):
        for param in self.coarse_branch.parameters():
            param.requires_grad = False
        self.coarse_is_frozen = True

    def get_coarse_displacement(self, coords):
        coarse_disp = self.coarse_branch(coords)
        return self.coarse_scale * coarse_disp

    def get_fine_displacement(self, coords):
        if not self.is_dual or self.fine_branch is None:
            raise ValueError("get_fine_displacement is only available for dual SIREN")
        fine_disp = self.fine_branch(coords)
        return self.fine_scale * fine_disp

    def forward(self, coords):
        coarse_disp = self.get_coarse_displacement(coords)

        if not self.is_dual or not self.fine_branch_is_active:
            return coarse_disp

        fine_disp = self.get_fine_displacement(coords)
        if self.training:
            return coarse_disp, fine_disp
        return coarse_disp + fine_disp


class DualSIREN(Siren):
    """
    Compatibility wrapper around Siren configured for dual-branch mode.
    """

    def __init__(
        self,
        in_features=3,
        out_features=3,
        hidden_features=256,
        hidden_layers=2,
        coarse_omega0=10,
        fine_omega0=30,
        coarse_scale=0.5,
        fine_scale=0.1,
        fine_branch_is_active=False,
    ):
        layers = [in_features]
        layers.extend([hidden_features] * (hidden_layers + 1))
        layers.append(out_features)
        super().__init__(
            layers=layers,
            is_dual=True,
            coarse_omega0=coarse_omega0,
            fine_omega0=fine_omega0,
            coarse_scale=coarse_scale,
            fine_scale=fine_scale,
            fine_branch_is_active=fine_branch_is_active,
        )
