#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Train PINN power flow model (GNN + physics loss).
"""

import argparse
import csv
import pickle
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch_geometric.loader import DataLoader as GeometricDataLoader

from .dataset import PFDatasetPinn, get_train_val_test_splits
from .model import GNNPowerFlow
from .physics_mp_model import PhysicsGNN
from .visualize_model import run_visualization
from .visualize_unknown import save_ybus_learned_vs_true
from .visualize_ybus_learning import save_ybus_learning_figures
from .ybus_param import YbusParameterizer, bnn_power_prediction


def _get_current_ybus_numpy(ybus_mode, ybus_param, Ybus_G, Ybus_B):
    if ybus_mode == "known":
        return Ybus_G.detach().cpu().numpy(), Ybus_B.detach().cpu().numpy()
    with torch.no_grad():
        G, B = ybus_param()
        return G.detach().cpu().numpy(), B.detach().cpu().numpy()


def _save_ybus_history(history_dir, epoch, ybus_mode, ybus_param, Ybus_G, Ybus_B):
    history_dir.mkdir(parents=True, exist_ok=True)
    G, B = _get_current_ybus_numpy(ybus_mode, ybus_param, Ybus_G, Ybus_B)
    np.savez_compressed(history_dir / f"ybus_epoch{epoch:04d}.npz", G=G, B=B, epoch=epoch, ybus_mode=ybus_mode)


def _ybus_sparse_indices(Ybus_G, Ybus_B, device):
    """
    Precompute COO row/col indices for all non-zero entries of Ybus.
    Returns (nz_rows, nz_cols) as LongTensors on the given device.
    Calling this once at training start avoids repeated O(n²) searches.
    """
    mask = (Ybus_G.abs() > 1e-12) | (Ybus_B.abs() > 1e-12)
    idx = mask.nonzero(as_tuple=False)
    return idx[:, 0].to(device), idx[:, 1].to(device)


def _ybus_sparse_indices_from_edges(edge_index, n_buses, device):
    """
    Sparse indices for unknown mode: bidirected edge pairs + all diagonal entries.
    edge_index: [2, E] numpy array of single-direction edges.
    """
    ei = torch.from_numpy(edge_index).long() if isinstance(edge_index, np.ndarray) else edge_index
    rows = torch.cat([ei[0], ei[1], torch.arange(n_buses)])
    cols = torch.cat([ei[1], ei[0], torch.arange(n_buses)])
    # Deduplicate
    pairs = torch.stack([rows, cols], dim=1)
    pairs = torch.unique(pairs, dim=0)
    return pairs[:, 0].to(device), pairs[:, 1].to(device)


def power_balance_residual(vm, va, G, B, p_pu, q_pu, slack_mask,
                           nz_rows=None, nz_cols=None):
    """
    Polar form power balance residual on PQ buses.
    If nz_rows/nz_cols provided, uses sparse COO computation O(nnz).
    Otherwise falls back to dense O(n²).
    """
    if nz_rows is not None:
        # Sparse: only compute contributions for non-zero Ybus entries
        va_diff = va[nz_rows] - va[nz_cols]
        cos_d = torch.cos(va_diff)
        sin_d = torch.sin(va_diff)
        G_nz = G[nz_rows, nz_cols]
        B_nz = B[nz_rows, nz_cols]
        contrib = vm[nz_cols] * (G_nz * cos_d + B_nz * sin_d)
        P_calc = vm * torch.zeros_like(vm).scatter_add(0, nz_rows, contrib)
        contrib_q = vm[nz_cols] * (G_nz * sin_d - B_nz * cos_d)
        Q_calc = vm * torch.zeros_like(vm).scatter_add(0, nz_rows, contrib_q)
    else:
        va_i = va.unsqueeze(1); va_j = va.unsqueeze(0)
        vm_j = vm.unsqueeze(0)
        cos_d = torch.cos(va_i - va_j); sin_d = torch.sin(va_i - va_j)
        P_calc = vm * (vm_j * (G * cos_d + B * sin_d)).sum(dim=1)
        Q_calc = vm * (vm_j * (G * sin_d - B * cos_d)).sum(dim=1)

    pq_mask = ~slack_mask
    resid_P = p_pu - P_calc
    resid_Q = q_pu - Q_calc
    if pq_mask.sum() > 0:
        return resid_P[pq_mask], resid_Q[pq_mask]
    return resid_P, resid_Q


def physics_loss(y_vm_pred, y_va_pred, p_mw, q_mvar, slack_mask, Ybus_G, Ybus_B,
                 base_mva, scaler, nz_rows=None, nz_cols=None):
    """Polar form physics loss, sparse when nz_rows/nz_cols given."""
    vm_phys = y_vm_pred * scaler["vm_std"] + scaler["vm_mean"]
    va_rad = y_va_pred * scaler["va_std"] + scaler["va_mean"]
    p_pu = p_mw / base_mva
    q_pu = q_mvar / base_mva
    resid_P, resid_Q = power_balance_residual(
        vm_phys, va_rad, Ybus_G, Ybus_B, p_pu, q_pu, slack_mask, nz_rows, nz_cols
    )
    return (resid_P ** 2).mean() + (resid_Q ** 2).mean()


def physics_loss_bnn(y_vm_pred, y_va_pred, p_mw, q_mvar, slack_mask, WG, WB, bp, bq,
                     base_mva, scaler, nz_rows=None, nz_cols=None):
    """
    BNN bilinear form physics loss.
    Sparse when nz_rows/nz_cols given — O(nnz) instead of O(n²).
    """
    vm = y_vm_pred * scaler["vm_std"] + scaler["vm_mean"]
    va = y_va_pred * scaler["va_std"] + scaler["va_mean"]
    y_mu = vm * torch.cos(va)
    y_omega = vm * torch.sin(va)
    p_pu = p_mw / base_mva
    q_pu = q_mvar / base_mva

    if nz_rows is not None:
        # Sparse: only compute for non-zero Ybus entries
        G_nz = WG[nz_rows, nz_cols]
        B_nz = WB[nz_rows, nz_cols]
        yy_nz = y_mu[nz_rows] * y_mu[nz_cols] + y_omega[nz_rows] * y_omega[nz_cols]
        yw_nz = y_omega[nz_rows] * y_mu[nz_cols] - y_mu[nz_rows] * y_omega[nz_cols]
        S1 = yy_nz * G_nz + yw_nz * B_nz
        S2 = yw_nz * G_nz - yy_nz * B_nz
        n = y_mu.shape[0]
        yp = torch.zeros(n, dtype=y_mu.dtype, device=y_mu.device).scatter_add(0, nz_rows, S1) + bp
        yq = torch.zeros(n, dtype=y_mu.dtype, device=y_mu.device).scatter_add(0, nz_rows, S2) + bq
    else:
        yp, yq = bnn_power_prediction(y_mu, y_omega, WG, WB, bp, bq)

    resid_P = p_pu - yp
    resid_Q = q_pu - yq
    pq_mask = ~slack_mask
    if pq_mask.sum() > 0:
        return (resid_P[pq_mask] ** 2).mean() + (resid_Q[pq_mask] ** 2).mean()
    return (resid_P ** 2).mean() + (resid_Q ** 2).mean()


def branch_loss_supervision(y_vm_pred, y_va_pred, p_loss_true,
                             ybus_param, nz_rows, nz_cols, scaler, base_mva, pq_mask=None):
    """
    Compute branch loss supervision loss:  P_loss_pred = P_from + P_to
    P_loss_ij = G_ij * (Vi² + Vj² - 2*Vi*Vj*cos(θi-θj))

    This provides direct gradient for G_ij regardless of its magnitude,
    solving the unidentifiability problem for the conductance matrix.

    Args:
        p_loss_true: [n_edges] true branch losses in MW (p_from + p_to)
        ybus_param:  YbusParameterizer (unknown mode) with G_edge
        nz_rows/cols: sparse Ybus indices
    """
    vm = y_vm_pred * scaler["vm_std"] + scaler["vm_mean"]
    va = y_va_pred * scaler["va_std"] + scaler["va_mean"]

    # Get G_edge and edge_index from ybus_param
    G_edge = ybus_param.G_edge          # [n_edges] off-diagonal G values (negative)
    ei = ybus_param._edge_index         # [2, n_edges] original edge index
    src, dst = ei[0], ei[1]

    # P_loss_ij = G_ij * (Vi² + Vj² - 2*Vi*Vj*cos(θi-θj))
    # Note: off-diagonal G_ij in Ybus is negative, so |G_ij| = -G_ij
    # Real line conductance g_ij = -G_ij (positive)
    g_ij = -G_edge  # physical conductance (positive for resistive lines)

    Vi = vm[src]; Vj = vm[dst]
    theta_ij = va[src] - va[dst]
    p_loss_pred_pu = g_ij * (Vi**2 + Vj**2 - 2 * Vi * Vj * torch.cos(theta_ij))
    p_loss_pred_mw = p_loss_pred_pu * base_mva

    # Only compare where true loss is available (non-NaN)
    loss_mask = ~torch.isnan(p_loss_true[:len(p_loss_pred_mw)])
    if loss_mask.sum() == 0:
        return torch.tensor(0.0, device=vm.device)

    return torch.nn.functional.mse_loss(
        p_loss_pred_mw[loss_mask],
        p_loss_true[:len(p_loss_pred_mw)][loss_mask]
    )


def train_epoch(model, loader, optimizer, device, scaler, base_mva,
                ybus_param=None, Ybus_G=None, Ybus_B=None,
                bp=None, bq=None, physics_form="polar",
                lambda_va=1.0, lambda_physics=0.1,
                nz_rows=None, nz_cols=None,
                lambda_branch=0.0, lambda_ybus_reg=0.0,
                lambda_loss_sup=0.0):
    model.train()
    if ybus_param is not None:
        ybus_param.train()
    total_loss = 0.0
    loss_data_sum = 0.0
    loss_phys_sum = 0.0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        slack = getattr(data, "slack_mask", None)
        va_ref = getattr(data, "va_ref_norm", None)
        n_orig = getattr(data, "n_orig_edges", None)
        # PhysicsGNN needs physical p_pu, q_pu; GNNPowerFlow does not
        _is_physics = isinstance(model, PhysicsGNN)
        extra_phys = {}
        if _is_physics:
            extra_phys = {"p_pu": data.p_mw / base_mva,
                          "q_pu": data.q_mvar / base_mva}
        y_vm_pred, y_va_pred, y_branch = model(
            data.x, data.edge_index, data.edge_attr, data.batch,
            slack_mask=slack, va_ref_norm=va_ref, n_orig_edges=n_orig,
            **extra_phys,
        )

        loss_vm = torch.nn.functional.mse_loss(y_vm_pred, data.y_vm)
        loss_va = torch.nn.functional.mse_loss(y_va_pred, data.y_va)
        loss_data = loss_vm + lambda_va * loss_va

        # Multi-task branch flow loss.
        # edge_index layout per graph: [n_orig forward edges | n_orig reverse edges].
        # In a batch they are concatenated: [G0_fwd, G0_rev, G1_fwd, G1_rev, ...].
        if lambda_branch > 0 and y_branch is not None and hasattr(data, "y_pf"):
            n_e = int(data.n_orig_edges.view(-1)[0])
            n_g = int(data.batch.max().item()) + 1 if data.batch is not None else 1
            dev = y_branch.device
            g_idx = torch.arange(n_g, device=dev)
            k_idx = torch.arange(n_e, device=dev)
            # Position in y_branch for forward edges of each graph
            fwd_pos = (g_idx[:, None] * (2 * n_e) + k_idx[None, :]).flatten()
            # Corresponding label index
            lab_pos = (g_idx[:, None] * n_e + k_idx[None, :]).flatten()
            pf_mask = data.pf_mask[lab_pos]
            if pf_mask.any():
                loss_pf = torch.nn.functional.mse_loss(
                    y_branch[fwd_pos][pf_mask, 0], data.y_pf[lab_pos][pf_mask])
                loss_qf = torch.nn.functional.mse_loss(
                    y_branch[fwd_pos][pf_mask, 1], data.y_qf[lab_pos][pf_mask])
                loss_data = loss_data + lambda_branch * (loss_pf + loss_qf)

        if ybus_param is not None:
            WG_d, WB_d = ybus_param()
        else:
            WG_d = Ybus_G.to(device)
            WB_d = Ybus_B.to(device)

        batch_idx = data.batch if hasattr(data, "batch") else None
        phys_fn = physics_loss_bnn if physics_form == "bnn" else physics_loss

        # For N-1 training: each sample may have its own Ybus stored in data.Ybus_G/B
        # We compute physics loss per-graph and use per-sample Ybus when available
        has_per_sample_ybus = hasattr(data, 'Ybus_G') and data.Ybus_G is not None

        if batch_idx is None:
            if has_per_sample_ybus:
                WG_s, WB_s = data.Ybus_G.to(device), data.Ybus_B.to(device)
                nz_r_s, nz_c_s = _ybus_sparse_indices(WG_s, WB_s, device)
            else:
                WG_s, WB_s, nz_r_s, nz_c_s = WG_d, WB_d, nz_rows, nz_cols
            extra = dict(nz_rows=nz_r_s, nz_cols=nz_c_s)
            if physics_form == "bnn":
                loss_phys = phys_fn(y_vm_pred, y_va_pred, data.p_mw, data.q_mvar,
                                    slack, WG_s, WB_s, bp, bq, base_mva, scaler, **extra)
            else:
                loss_phys = phys_fn(y_vm_pred, y_va_pred, data.p_mw, data.q_mvar,
                                    slack, WG_s, WB_s, base_mva, scaler, **extra)
        else:
            loss_phys_list = []
            for g in range(batch_idx.max().item() + 1):
                idx = batch_idx == g
                # Per-sample Ybus: each graph in the batch may have different topology
                if has_per_sample_ybus:
                    # data.Ybus_G is batched as [n_graphs*n*n] — reshape per graph
                    n_b = int(WG_d.shape[0]) if WG_d is not None else 14
                    WG_g = data.Ybus_G.view(-1, n_b, n_b)[g].to(device)
                    WB_g = data.Ybus_B.view(-1, n_b, n_b)[g].to(device)
                    nz_r_g, nz_c_g = _ybus_sparse_indices(WG_g, WB_g, device)
                else:
                    WG_g, WB_g, nz_r_g, nz_c_g = WG_d, WB_d, nz_rows, nz_cols
                extra_g = dict(nz_rows=nz_r_g, nz_cols=nz_c_g)
                if physics_form == "bnn":
                    loss_phys_list.append(phys_fn(
                        y_vm_pred[idx], y_va_pred[idx],
                        data.p_mw[idx], data.q_mvar[idx],
                        slack[idx], WG_g, WB_g, bp, bq, base_mva, scaler, **extra_g))
                else:
                    loss_phys_list.append(phys_fn(
                        y_vm_pred[idx], y_va_pred[idx],
                        data.p_mw[idx], data.q_mvar[idx],
                        slack[idx], WG_g, WB_g, base_mva, scaler, **extra_g))
            loss_phys = torch.stack(loss_phys_list).mean()

        loss = loss_data + lambda_physics * loss_phys

        # Branch loss supervision: P_from + P_to directly constrains G_ij
        # This is the key signal for G identification (otherwise G is unobservable).
        if lambda_loss_sup > 0 and ybus_param is not None and hasattr(ybus_param, 'G_edge'):
            if hasattr(data, 'p_to_mw') and hasattr(data, 'p_from_mw_raw'):
                # p_loss_true has shape [B * n_edges] for a batch of B graphs.
                # G_edge is shared across all graphs (same topology).
                # Tile predictions per graph and compute branch loss for whole batch.
                n_e = int(ybus_param._edge_index.shape[1])  # edges per graph
                ei  = ybus_param._edge_index                 # [2, n_e]
                g_ij = -ybus_param.G_edge                    # [n_e] physical conductance
                p_loss_true = data.p_from_mw_raw + data.p_to_mw  # [B * n_e]
                n_g = len(p_loss_true) // n_e

                vm  = y_vm_pred * scaler["vm_std"] + scaler["vm_mean"]
                va  = y_va_pred * scaler["va_std"]  + scaler["va_mean"]

                # Expand edge indices for all graphs in batch
                n_b = int(data.batch.max().item()) + 1 if data.batch is not None else 1
                if data.batch is not None:
                    counts = torch.bincount(data.batch, minlength=n_b)
                    offset = torch.cat([
                        torch.zeros(1, dtype=torch.long, device=device),
                        counts.cumsum(0)[:-1],
                    ])
                else:
                    offset = torch.zeros(1, dtype=torch.long, device=device)
                src_b = (ei[0].unsqueeze(0) + offset.unsqueeze(1)).flatten()
                dst_b = (ei[1].unsqueeze(0) + offset.unsqueeze(1)).flatten()
                g_b   = g_ij.repeat(n_b)

                Vi = vm[src_b]; Vj = vm[dst_b]
                theta = va[src_b] - va[dst_b]
                p_loss_pred_mw = g_b * (Vi**2 + Vj**2 - 2*Vi*Vj*torch.cos(theta)) * base_mva

                loss_mask = ~torch.isnan(p_loss_true)
                if loss_mask.any():
                    loss_g = torch.nn.functional.mse_loss(
                        p_loss_pred_mw[loss_mask], p_loss_true[loss_mask])
                    loss = loss + lambda_loss_sup * loss_g

        # Ybus regularization: pull B_edge toward physical initialization
        if lambda_ybus_reg > 0 and ybus_param is not None:
            yp = ybus_param
            if hasattr(yp, 'B_phys_init') and yp.B_phys_init is not None:
                B_cur = torch.nn.functional.softplus(yp.B_edge_raw) \
                        if yp.constrain_B else yp.B_edge
                G_cur = yp.G_edge
                loss_reg = ((B_cur - yp.B_phys_init)**2).mean() + \
                           ((G_cur - yp.G_phys_init)**2).mean()
                loss = loss + lambda_ybus_reg * loss_reg

        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        loss_data_sum += loss_data.item()
        loss_phys_sum += loss_phys.item()
    n = len(loader)
    return total_loss / n, loss_data_sum / n, loss_phys_sum / n


@torch.no_grad()
def eval_epoch(model, loader, device, lambda_va=1.0, base_mva=100.0):
    model.eval()
    total_loss = 0.0
    vm_mae_sum = 0.0
    va_mae_sum = 0.0
    n = 0
    for data in loader:
        data = data.to(device)
        slack = getattr(data, "slack_mask", None)
        va_ref = getattr(data, "va_ref_norm", None)
        _extra_eval = {}
        if isinstance(model, PhysicsGNN) and hasattr(data, 'p_mw'):
            _extra_eval = {"p_pu": data.p_mw / base_mva,
                           "q_pu": data.q_mvar / base_mva}
        y_vm_pred, y_va_pred, _ = model(
            data.x, data.edge_index, data.edge_attr, data.batch,
            slack_mask=slack, va_ref_norm=va_ref, **_extra_eval,
        )
        loss_vm = torch.nn.functional.mse_loss(y_vm_pred, data.y_vm)
        loss_va = torch.nn.functional.mse_loss(y_va_pred, data.y_va)
        loss = loss_vm + lambda_va * loss_va
        total_loss += loss.item()
        vm_mae_sum += torch.abs(y_vm_pred - data.y_vm).sum().item()
        va_mae_sum += torch.abs(y_va_pred - data.y_va).sum().item()
        n += data.y_vm.numel()
    return total_loss / len(loader), vm_mae_sum / n, va_mae_sum / n


def main():
    parser = argparse.ArgumentParser(description="Train PINN power flow model")
    parser.add_argument("--data_dir", default="gnn_pinn/data/case14_pinn")
    parser.add_argument("--save_path", default="gnn_pinn/checkpoints/pf_pinn.pt")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lambda_va", type=float, default=6.0)
    parser.add_argument("--lambda_physics", type=float, default=0.1)
    parser.add_argument("--lambda_branch", type=float, default=0.5,
                        help="Multi-task branch flow loss weight (0 disables, default 0.5)")
    parser.add_argument("--phys_init", action="store_true", default=False,
                        help="Initialize B_edge/G_edge from line parameters (r,x) instead of random")
    parser.add_argument("--constrain_B", action="store_true", default=False,
                        help="Enforce B_edge > 0 via softplus parameterization (inductive lines)")
    parser.add_argument("--lambda_ybus_reg", type=float, default=0.0,
                        help="Regularize B/G_edge toward physical initialization (0 disables)")
    parser.add_argument("--lambda_loss_sup", type=float, default=0.0,
                        help="Branch loss supervision weight for G identification: "
                             "penalizes |P_from+P_to - G_ij*(Vi²+Vj²-2ViVj cosθ)|²")
    parser.add_argument("--train_noise", type=float, default=0.0,
                        help="Gaussian noise std on P/Q inputs (normalized units) to "
                             "simulate PMU measurement errors. 0.01 ≈ 1%% noise, 0=off")
    parser.add_argument("--model_type", default="gat", choices=["gat", "physics"],
                        help="gat: GAT baseline; physics: PhysicsGNN with physics-aware messages")
    parser.add_argument("--n_iters", type=int, default=4,
                        help="PhysicsGNN: number of physics message passing iterations")
    parser.add_argument("--ybus_mode", default="known",
                        choices=["known", "unknown", "partial"],
                        help="known: fixed Ybus; unknown: learn from scratch; partial: mask")
    parser.add_argument("--physics_form", default="bnn",
                        choices=["polar", "bnn"],
                        help="polar: polar coords; bnn: bilinear rectangular")
    parser.add_argument("--save_figures", action="store_true", default=True,
                        help="Save model_figures after training (default True)")
    parser.add_argument("--no_save_figures", action="store_false", dest="save_figures",
                        help="Do not save figures")
    parser.add_argument("--figures_dir", default=None,
                        help="Output dir for figures; default: save_path.parent/figures/<save_stem>")
    parser.add_argument("--results_csv", default="gnn_pinn/results/test_results.csv",
                        help="CSV file to append test results")
    parser.add_argument("--save_ybus_history", action="store_true", default=True,
                        help="Save Ybus snapshots during training (default True)")
    parser.add_argument("--no_save_ybus_history", action="store_false", dest="save_ybus_history",
                        help="Do not save Ybus snapshots during training")
    parser.add_argument("--ybus_history_every", type=int, default=50,
                        help="Save Ybus snapshot every N epochs")
    parser.add_argument("--early_stop_patience", type=int, default=80,
                        help="Stop if val_loss doesn't improve for N epochs (0 disables)")
    parser.add_argument("--early_stop_min_delta", type=float, default=0.0,
                        help="Minimum decrease in val_loss to count as improvement")
    parser.add_argument("--no_bnn_bias", action="store_true",
                        help="Fix bp,bq=0 in BNN form to improve Ybus identifiability (no supervision)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir)
    if not (data_dir / "graph_info.pkl").exists():
        raise FileNotFoundError(f"Dataset not found: {data_dir}")

    full_dataset = PFDatasetPinn(data_dir, normalize=False, ybus_mode=args.ybus_mode)
    train_idx, val_idx, test_idx = get_train_val_test_splits(
        full_dataset, train_ratio=0.7, val_ratio=0.15, seed=args.seed
    )

    train_dataset = PFDatasetPinn(
        data_dir, indices=train_idx, normalize=True,
        scaler=None, ybus_mode=args.ybus_mode,
        train_noise=args.train_noise,        # noise only on training set
    )
    val_dataset = PFDatasetPinn(
        data_dir, indices=val_idx, normalize=True,
        scaler=train_dataset.scaler, ybus_mode=args.ybus_mode,
        train_noise=0.0,                     # no noise for val/test
    )
    test_dataset = PFDatasetPinn(
        data_dir, indices=test_idx, normalize=True,
        scaler=train_dataset.scaler, ybus_mode=args.ybus_mode,
        train_noise=0.0,
    )

    train_loader = GeometricDataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )
    val_loader = GeometricDataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False
    )
    test_loader = GeometricDataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False
    )

    base_mva = train_dataset.base_mva
    scaler = train_dataset.scaler
    n_buses = train_dataset.graph_info["n_buses"]
    edge_index = train_dataset.graph_info["edge_index"]
    in_channels = 5
    # edge_attr: [r, x, max_i, length, in_service] — 5 dims with topology flag
    ea_sample = train_dataset.edge_attr
    edge_dim = int(ea_sample.shape[1]) if ea_sample is not None else 4

    ybus_param = None
    Ybus_G = None
    Ybus_B = None
    if args.ybus_mode == "known":
        Ybus_G = train_dataset.Ybus_G
        Ybus_B = train_dataset.Ybus_B
    else:
        _ea_np = train_dataset.graph_info.get("edge_attr")  # [n_edges, 4] = [r,x,max_i,len]
        ybus_param = YbusParameterizer(
            n_buses=n_buses,
            edge_index=edge_index,
            ybus_mode=args.ybus_mode,
            Ybus_G=train_dataset.Ybus_G.numpy() if train_dataset.Ybus_G is not None else None,
            Ybus_B=train_dataset.Ybus_B.numpy() if train_dataset.Ybus_B is not None else None,
            mask_G=train_dataset.mask_G,
            mask_B=train_dataset.mask_B,
            init_scale=0.01,
            edge_attr=_ea_np if args.phys_init else None,
            constrain_B=args.constrain_B,
        ).to(device)
        if args.phys_init and args.ybus_mode == "unknown":
            print(f"Physical init: B_edge from x/(r²+x²), G_edge from -r/(r²+x²)")
            if args.constrain_B:
                print("  B_edge constrained via softplus (B > 0)")

    if args.model_type == "physics":
        # PhysicsGNN always needs Ybus (for sparse indices + initialization),
        # even in unknown mode where it becomes learnable.
        if "Ybus_G" in train_dataset.graph_info:
            Ybus_G_np = train_dataset.graph_info["Ybus_G"].astype(np.float32)
            Ybus_B_np = train_dataset.graph_info["Ybus_B"].astype(np.float32)
        elif train_dataset.Ybus_G is not None:
            Ybus_G_np = train_dataset.Ybus_G.numpy()
            Ybus_B_np = train_dataset.Ybus_B.numpy()
        else:
            raise ValueError("PhysicsGNN requires Ybus_G/B in graph_info")
        _ea_np_phys = train_dataset.graph_info.get("edge_attr")  # for physical init in unknown mode
        model = PhysicsGNN(
            Ybus_G=Ybus_G_np, Ybus_B=Ybus_B_np, n_buses=n_buses,
            in_channels=in_channels, edge_dim=edge_dim,
            hidden_channels=args.hidden, n_iters=args.n_iters,
            ybus_mode=args.ybus_mode if args.ybus_mode in ("known","unknown") else "known",
            edge_attr=_ea_np_phys if args.ybus_mode == "unknown" else None,
        ).to(device)
        print(f"PhysicsGNN: n_iters={args.n_iters}, nnz={model.nz_rows.shape[0]}, "
              f"ybus_mode={args.ybus_mode}")
    else:
        model = GNNPowerFlow(
            in_channels=in_channels,
            edge_dim=edge_dim,
            hidden_channels=args.hidden,
            num_layers=args.num_layers,
        ).to(device)

    bp, bq = None, None
    if args.physics_form == "bnn":
        bp = torch.zeros(n_buses, device=device)
        bq = torch.zeros(n_buses, device=device)
        if not args.no_bnn_bias:
            bp = torch.nn.Parameter(bp)
            bq = torch.nn.Parameter(bq)

    params = list(model.parameters())
    if ybus_param is not None:
        params += list(ybus_param.parameters())
    if bp is not None and isinstance(bp, torch.nn.Parameter):
        params += [bp, bq]
    optimizer = torch.optim.Adam(params, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=20
    )

    # Precompute sparse Ybus indices (done once; avoids O(n²) dense ops per forward pass).
    if args.ybus_mode == "unknown":
        nz_rows, nz_cols = _ybus_sparse_indices_from_edges(edge_index, n_buses, device)
    else:
        G_ref = train_dataset.Ybus_G if train_dataset.Ybus_G is not None else torch.zeros(n_buses, n_buses)
        B_ref = train_dataset.Ybus_B if train_dataset.Ybus_B is not None else torch.zeros(n_buses, n_buses)
        nz_rows, nz_cols = _ybus_sparse_indices(G_ref, B_ref, device)
    nnz = nz_rows.shape[0]
    density = nnz / (n_buses * n_buses) * 100
    print(f"Sparse physics loss: {nnz} non-zeros / {n_buses}² = {density:.2f}% density "
          f"(speedup vs dense: {n_buses**2 // max(nnz,1)}×)")

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    ybus_hist_dir = save_path.parent / "ybus_history" / save_path.stem
    if args.save_ybus_history:
        if ybus_hist_dir.exists():
            shutil.rmtree(ybus_hist_dir)
        ybus_hist_dir.mkdir(parents=True, exist_ok=True)
        _save_ybus_history(ybus_hist_dir, 0, args.ybus_mode, ybus_param, Ybus_G, Ybus_B)

    best_val_loss = float("inf")
    no_improve = 0
    history = {"epoch": [], "train_loss": [], "data_loss": [], "phys_loss": [], "val_loss": [], "vm_mae": [], "va_mae": []}
    for epoch in range(1, args.epochs + 1):
        train_loss, data_loss, phys_loss = train_epoch(
            model, train_loader, optimizer, device,
            scaler, base_mva,
            ybus_param=ybus_param,
            Ybus_G=Ybus_G,
            Ybus_B=Ybus_B,
            bp=bp,
            bq=bq,
            physics_form=args.physics_form,
            lambda_va=args.lambda_va,
            lambda_physics=args.lambda_physics,
            nz_rows=nz_rows,
            nz_cols=nz_cols,
            lambda_branch=args.lambda_branch,
            lambda_ybus_reg=args.lambda_ybus_reg,
            lambda_loss_sup=args.lambda_loss_sup,
        )
        val_loss, vm_mae, va_mae = eval_epoch(
            model, val_loader, device, lambda_va=args.lambda_va, base_mva=base_mva
        )
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["data_loss"].append(data_loss)
        history["phys_loss"].append(phys_loss)
        history["val_loss"].append(val_loss)
        history["vm_mae"].append(vm_mae)
        history["va_mae"].append(va_mae)
        if val_loss < (best_val_loss - args.early_stop_min_delta):
            best_val_loss = val_loss
            no_improve = 0
            ckpt_dict = {
                "model": model.state_dict(),
                "scaler": scaler,
                "args": vars(args),
            }
            if ybus_param is not None:
                ckpt_dict["ybus_param"] = ybus_param.state_dict()
            if bp is not None:
                ckpt_dict["bp"] = bp.detach().cpu()
                ckpt_dict["bq"] = bq.detach().cpu()
            torch.save(ckpt_dict, save_path)
        else:
            no_improve += 1
        scheduler.step(val_loss)
        if epoch % 20 == 0 or epoch == 1:
            print(
                f"Epoch {epoch}: train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
                f"Vm_MAE={vm_mae:.4f} Va_MAE={va_mae:.4f}"
            )
        if args.save_ybus_history and (epoch % max(args.ybus_history_every, 1) == 0 or epoch == args.epochs):
            _save_ybus_history(ybus_hist_dir, epoch, args.ybus_mode, ybus_param, Ybus_G, Ybus_B)
        if args.early_stop_patience > 0 and no_improve >= args.early_stop_patience:
            print(f"Early stopping at epoch {epoch} (best val_loss={best_val_loss:.6f})")
            break

    print("Loading best model for test...")
    ckpt = torch.load(save_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    test_loss, test_vm_mae, test_va_mae = eval_epoch(
        model, test_loader, device, lambda_va=args.lambda_va, base_mva=base_mva
    )
    print(
        f"Test: loss={test_loss:.6f} Vm_MAE={test_vm_mae:.4f} Va_MAE={test_va_mae:.4f}"
    )

    scaler_path = save_path.with_suffix(".scaler.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump(ckpt["scaler"], f)
    print(f"Saved model to {save_path}, scaler to {scaler_path}")

    if args.save_figures:
        figs_dir = Path(args.figures_dir or (save_path.parent / "figures" / save_path.stem))
        figs_dir.mkdir(parents=True, exist_ok=True)
        # Plot loss vs epoch
        if history["epoch"]:
            fig, axes = plt.subplots(2, 2, figsize=(10, 8))
            epochs = history["epoch"]
            axes[0, 0].plot(epochs, history["train_loss"], label="train_loss")
            axes[0, 0].plot(epochs, history["val_loss"], label="val_loss")
            axes[0, 0].set_xlabel("epoch")
            axes[0, 0].set_ylabel("loss")
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            axes[0, 0].set_title("Total loss vs epoch")
            axes[0, 1].plot(epochs, history["data_loss"], label="data_loss")
            axes[0, 1].plot(epochs, history["phys_loss"], label="phys_loss")
            axes[0, 1].set_xlabel("epoch")
            axes[0, 1].set_ylabel("loss")
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
            axes[0, 1].set_title("Data loss & Physics loss vs epoch")
            axes[1, 0].plot(epochs, history["vm_mae"], color="C2", label="Vm MAE")
            axes[1, 0].set_xlabel("epoch")
            axes[1, 0].set_ylabel("Vm MAE")
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            axes[1, 0].set_title("Vm MAE vs epoch")
            axes[1, 1].plot(epochs, history["va_mae"], color="C3", label="Va MAE")
            axes[1, 1].set_xlabel("epoch")
            axes[1, 1].set_ylabel("Va MAE")
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
            axes[1, 1].set_title("Va MAE vs epoch")
            plt.tight_layout()
            plt.savefig(figs_dir / "07_loss_curves.png", dpi=140, bbox_inches="tight")
            plt.close()
        run_visualization(
            str(data_dir),
            str(save_path),
            output_dir=str(figs_dir),
            fmt="png",
        )
        print(f"Figures saved to {figs_dir}")
        # Ybus visuals
        if args.save_ybus_history:
            # Produces:
            # - 03_Ybus_learned_vs_true.png (from history final snapshot)
            # - 05_ybus_error_curve.png
            # - 06_ybus_init_final_delta.png
            save_ybus_learning_figures(
                data_dir=data_dir,
                history_dir=ybus_hist_dir,
                out_dir=figs_dir,
            )
        elif args.ybus_mode in ("unknown", "partial"):
            # Fallback: only final learned-vs-true from checkpoint
            save_ybus_learned_vs_true(
                data_dir=str(data_dir),
                checkpoint=str(save_path),
                output_dir=str(figs_dir),
            )

    if args.results_csv:
        csv_path = Path(args.results_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "model": save_path.stem,
            "data_dir": str(data_dir),
            "ybus_mode": getattr(args, "ybus_mode", "-"),
            "physics_form": getattr(args, "physics_form", "-"),
            "test_loss": f"{test_loss:.6f}",
            "Vm_MAE": f"{test_vm_mae:.6f}",
            "Va_MAE": f"{test_va_mae:.6f}",
            "save_path": str(save_path),
            "timestamp": datetime.now().isoformat(),
        }
        file_exists = csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            if not file_exists:
                w.writeheader()
            w.writerow(row)
        print(f"Results appended to {csv_path}")


if __name__ == "__main__":
    main()
