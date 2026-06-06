# -*- coding: utf-8 -*-
"""
GNN model for power flow prediction (same as models.model).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GNNPowerFlow(nn.Module):
    """
    GNN for power flow: predicts Vm and Va at each bus.
    """

    def __init__(
        self,
        in_channels=5,
        edge_dim=4,
        hidden_channels=64,
        num_layers=3,
        dropout=0.1,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.lns = nn.ModuleList()

        self.convs.append(
            GATConv(
                in_channels,
                hidden_channels,
                edge_dim=edge_dim,
                add_self_loops=True,
            )
        )
        self.lns.append(nn.LayerNorm(hidden_channels))

        for _ in range(num_layers - 1):
            self.convs.append(
                GATConv(
                    hidden_channels,
                    hidden_channels,
                    edge_dim=edge_dim,
                    add_self_loops=True,
                )
            )
            self.lns.append(nn.LayerNorm(hidden_channels))

        self.mlp_vm = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )
        self.mlp_va = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels * 3),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels * 3, hidden_channels * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )
        self.va_skip = nn.Sequential(
            nn.Linear(2, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1),
        )

        # Branch flow head: (h_src || h_dst || edge_attr) → (P_from, Q_from)
        # Provides extra supervised signal per sample for multi-task learning.
        self.mlp_branch = nn.Sequential(
            nn.Linear(hidden_channels * 2 + edge_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, 2),  # (P_from_norm, Q_from_norm)
        )

    def forward(self, x, edge_index, edge_attr, batch=None, slack_mask=None, va_ref_norm=None,
                n_orig_edges=None):
        h = x
        for i in range(self.num_layers):
            h = self.convs[i](h, edge_index, edge_attr)
            h = self.lns[i](h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)

        y_vm = self.mlp_vm(h).squeeze(-1)
        y_va = self.mlp_va(h).squeeze(-1) + self.va_skip(x[:, :2]).squeeze(-1)

        if slack_mask is not None and va_ref_norm is not None:
            ref = va_ref_norm if (va_ref_norm.dim() == 0 or va_ref_norm.numel() == 1) else va_ref_norm[0]
            y_va = torch.where(slack_mask, ref.to(y_va.dtype).expand_as(y_va), y_va)

        # Branch flow prediction for all edges (multi-task).
        # Forward edges for each graph occupy the first n_orig_edges slots of that graph's
        # edge block; the loss function extracts them by position.
        branch_feat = torch.cat([h[edge_index[0]], h[edge_index[1]], edge_attr], dim=-1)
        y_branch = self.mlp_branch(branch_feat)  # [total_edges, 2]

        return y_vm, y_va, y_branch


def predict_exact(model, data, Ybus_G, Ybus_B, base_mva, scaler,
                  tol=1e-5, max_iter=5, device=None,
                  net=None, bus_order=None):
    """
    GNN warm-start + Newton-Raphson correction.

    Two backends:
    - Simple NR (default): fast, works for all-PQ networks (case14).
    - Pandapower NR (when ``net`` is provided): handles PV buses, Q limits,
      tap changers — needed for realistic networks like case118/case300.

    Args:
        model:      trained GNNPowerFlow or PhysicsGNN
        data:       PyG Data object (single graph, batch_size=1)
        Ybus_G/B:   [n,n] numpy float64 admittance matrices
        base_mva:   system base (e.g. 100.0)
        scaler:     normalisation dict from dataset
        tol:        NR convergence tolerance (default 1e-5)
        max_iter:   max NR iterations (default 5)
        net:        optional pandapower net for full NR (handles PV buses)
        bus_order:  bus id ordering matching the dataset (needed with ``net``)

    Returns:
        vm_pu  [n] voltage magnitudes in per-unit
        va_rad [n] voltage angles in radians
        n_iter int  iterations used
        converged bool
    """
    import numpy as np

    # --- GNN inference ---
    y_vm_n, y_va_n = predict(model, data, device=device)
    vm_gnn = (y_vm_n.cpu().numpy() * scaler["vm_std"] + scaler["vm_mean"]).astype(np.float64)
    va_gnn = (y_va_n.cpu().numpy() * scaler["va_std"] + scaler["va_mean"]).astype(np.float64)

    # --- Backend A: pandapower NR (recommended for PV-bus networks) ---
    if net is not None and bus_order is not None:
        import copy
        net2 = copy.deepcopy(net)
        # Seed pandapower with GNN predictions
        for k, b in enumerate(bus_order):
            if b in net2.res_bus.index:
                net2.res_bus.at[b, "vm_pu"]    = vm_gnn[k]
                net2.res_bus.at[b, "va_degree"] = va_gnn[k] * 180 / np.pi
        try:
            from pandapower.run import runpp
            runpp(net2, init="results", enforce_q_lims=False,
                  tolerance_mva=tol * base_mva, max_iteration=max_iter)
            vm_out = np.array([net2.res_bus.at[b, "vm_pu"]    for b in bus_order])
            va_out = np.array([net2.res_bus.at[b, "va_degree"] for b in bus_order]) * np.pi / 180
            return vm_out, va_out, -1, net2.converged
        except Exception:
            pass  # fall through to simple NR

    # --- Backend B: simple polar NR (all-PQ approximation) ---
    from .nr_warmstart import newton_raphson
    x_np = data.x.cpu().numpy()
    slack_mask = x_np[:, 3] > 0.5
    slack_idx = np.where(slack_mask)[0]
    pq_idx    = np.where(~slack_mask)[0]
    p_pu = data.p_mw.cpu().numpy().astype(np.float64) / base_mva
    q_pu = data.q_mvar.cpu().numpy().astype(np.float64) / base_mva
    vm_out, va_out, n_iter, converged, _ = newton_raphson(
        Ybus_G, Ybus_B, p_pu, q_pu,
        slack_idx, pq_idx, np.array([], dtype=int),
        Vm_init=vm_gnn, Va_init=va_gnn,
        tol=tol, max_iter=max_iter,
    )
    return vm_out, va_out, n_iter, converged


def predict(model, data, device=None):
    """Run model on a single Data or Batch. Returns (y_vm, y_va)."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        data = data.to(device)
        slack = getattr(data, "slack_mask", None)
        va_ref = getattr(data, "va_ref_norm", None)
        y_vm, y_va, _ = model(
            data.x,
            data.edge_index,
            data.edge_attr,
            data.batch if hasattr(data, "batch") else None,
            slack_mask=slack,
            va_ref_norm=va_ref,
        )
    return y_vm, y_va
