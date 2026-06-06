# -*- coding: utf-8 -*-
"""
Ybus parameterizer for PINN: supports known, unknown, and partial modes.
BNN bilinear power prediction (rectangular coordinates).
"""

import numpy as np
import torch
import torch.nn as nn


def bnn_power_prediction(y_mu, y_omega, WG, WB, bp, bq):
    """
    BNN bilinear power prediction.
    S1 = (y_mu y_mu^T + y_omega y_omega^T) * WG + (y_omega y_mu^T - y_mu y_omega^T) * WB
    S2 = (y_omega y_mu^T - y_mu y_omega^T) * WG - (y_mu y_mu^T + y_omega y_omega^T) * WB
    yp = S1.sum(dim=1) + bp, yq = S2.sum(dim=1) + bq
    """
    yy = y_mu.unsqueeze(1) @ y_mu.unsqueeze(0) + y_omega.unsqueeze(1) @ y_omega.unsqueeze(0)
    yw_mw = y_omega.unsqueeze(1) @ y_mu.unsqueeze(0) - y_mu.unsqueeze(1) @ y_omega.unsqueeze(0)
    S1 = yy * WG + yw_mw * WB
    S2 = yw_mw * WG - yy * WB
    yp = S1.sum(dim=1) + bp
    yq = S2.sum(dim=1) + bq
    return yp, yq


def _build_ybus_from_edges(edge_index, G_edge, B_edge, n_buses):
    """
    Build full G, B matrices from per-edge parameters.
    Off-diagonal: G[i,j] = G_edge[k] for edge k=(i,j), symmetric.
    Diagonal: G[i,i] = -sum_{j!=i} G[i,j] (Kirchhoff).
    """
    G = torch.zeros(n_buses, n_buses, dtype=G_edge.dtype, device=G_edge.device)
    B = torch.zeros(n_buses, n_buses, dtype=B_edge.dtype, device=B_edge.device)

    ei = edge_index[0]
    ej = edge_index[1]
    G[ei, ej] = G_edge
    G[ej, ei] = G_edge
    B[ei, ej] = B_edge
    B[ej, ei] = B_edge

    for i in range(n_buses):
        G[i, i] = -G[i, :].sum()
        B[i, i] = -B[i, :].sum()
    return G, B


class YbusParameterizer(nn.Module):
    """
    Parameterizes G, B for physics loss. Supports known / unknown / partial.
    """

    def __init__(
        self,
        n_buses,
        edge_index,
        ybus_mode="known",
        Ybus_G=None,
        Ybus_B=None,
        mask_G=None,
        mask_B=None,
        init_scale=0.01,
        edge_attr=None,       # [n_edges, 4] = [r, x, max_i, length] for physical init
        constrain_B=False,    # enforce B_edge > 0 (inductive lines) via softplus
    ):
        super().__init__()
        self.n_buses = n_buses
        self.edge_index = edge_index
        self.ybus_mode = ybus_mode

        if ybus_mode == "known":
            assert Ybus_G is not None and Ybus_B is not None
            self.register_buffer("G_fixed", torch.from_numpy(np.float32(Ybus_G)).float())
            self.register_buffer("B_fixed", torch.from_numpy(np.float32(Ybus_B)).float())
            return

        edge_index_t = torch.from_numpy(edge_index).long() if isinstance(edge_index, np.ndarray) else edge_index
        n_edges = edge_index_t.shape[1]

        if ybus_mode == "unknown":
            self.constrain_B = constrain_B
            self.register_buffer("_edge_index", edge_index_t)

            if edge_attr is not None:
                # Physical initialization from line parameters:
                #   B_ij^off-diag = x / (r²+x²)  (positive, inductive lines)
                #   G_ij^off-diag = -r / (r²+x²) (negative, off-diag)
                ea = torch.from_numpy(np.float32(edge_attr)) if isinstance(edge_attr, np.ndarray) \
                     else edge_attr.float()
                r = ea[:, 0]; x = ea[:, 1]
                denom = r**2 + x**2 + 1e-8
                B_phys = x / denom           # positive for inductive lines
                G_phys = -r / denom          # negative off-diagonal
                self.register_buffer("B_phys_init", B_phys)
                self.register_buffer("G_phys_init", G_phys)
                if constrain_B:
                    # Parameterize via softplus inverse so softplus(raw) ≈ B_phys
                    # softplus(x) = log(1+exp(x)); inverse ≈ log(exp(B)-1) for B>>0
                    raw_B = torch.log(torch.clamp(torch.expm1(B_phys), min=1e-6))
                    self.B_edge_raw = nn.Parameter(raw_B)
                else:
                    self.B_edge = nn.Parameter(B_phys.clone())
                self.G_edge = nn.Parameter(G_phys.clone())
            else:
                self.register_buffer("B_phys_init", None)
                self.register_buffer("G_phys_init", None)
                if constrain_B:
                    self.B_edge_raw = nn.Parameter(torch.full((n_edges,), 0.5))
                else:
                    self.B_edge = nn.Parameter(init_scale * torch.randn(n_edges))
                self.G_edge = nn.Parameter(init_scale * torch.randn(n_edges))

            # Learnable diagonal shunt (line charging, shunt elements).
            self.G_shunt = nn.Parameter(torch.zeros(n_buses))
            self.B_shunt = nn.Parameter(torch.zeros(n_buses))
            return

        if ybus_mode == "partial":
            assert Ybus_G is not None and Ybus_B is not None
            assert mask_G is not None and mask_B is not None
            G_np = np.float32(Ybus_G)
            B_np = np.float32(Ybus_B)
            mask_g = np.float32(mask_G)
            mask_b = np.float32(mask_B)
            # Treat mask==1 as "missing/unknown" entries to be learned.
            # Initialize fixed part with only the known entries; missing entries start at 0
            # (so epoch=0 error is generally non-zero and can decrease during training).
            G_known = G_np * (1.0 - mask_g)
            B_known = B_np * (1.0 - mask_b)
            self.register_buffer("G_fixed", torch.from_numpy(G_known).float())
            self.register_buffer("B_fixed", torch.from_numpy(B_known).float())
            self.register_buffer("mask_G", torch.from_numpy(mask_g).float())
            self.register_buffer("mask_B", torch.from_numpy(mask_b).float())
            # Learnable params represent the missing entries only (mask==1).
            # Start from 0 (or tiny random) on the missing entries.
            G_init = np.zeros_like(G_np, dtype=np.float32)
            B_init = np.zeros_like(B_np, dtype=np.float32)
            if init_scale and init_scale > 0:
                G_init = G_init + (init_scale * np.random.randn(*G_np.shape).astype(np.float32)) * mask_g
                B_init = B_init + (init_scale * np.random.randn(*B_np.shape).astype(np.float32)) * mask_b
            self.G_param = nn.Parameter(torch.from_numpy(G_init).float())
            self.B_param = nn.Parameter(torch.from_numpy(B_init).float())
            return

        raise ValueError(f"ybus_mode must be 'known', 'unknown', or 'partial', got {ybus_mode}")

    def forward(self):
        if self.ybus_mode == "known":
            return self.G_fixed, self.B_fixed

        if self.ybus_mode == "unknown":
            G_edge = self.G_edge
            B_edge = torch.nn.functional.softplus(self.B_edge_raw) \
                     if self.constrain_B else self.B_edge
            G, B = _build_ybus_from_edges(
                self._edge_index, G_edge, B_edge, self.n_buses
            )
            G = G + torch.diag(self.G_shunt)
            B = B + torch.diag(self.B_shunt)
            return G, B

        if self.ybus_mode == "partial":
            # Symmetrize the learnable part before applying mask to enforce Ybus symmetry.
            G_sym = (self.G_param + self.G_param.T) / 2
            B_sym = (self.B_param + self.B_param.T) / 2
            G = self.G_fixed + G_sym * self.mask_G
            B = self.B_fixed + B_sym * self.mask_B
            return G, B

        raise RuntimeError(f"Unknown ybus_mode: {self.ybus_mode}")
