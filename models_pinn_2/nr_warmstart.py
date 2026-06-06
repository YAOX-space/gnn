#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Newton-Raphson warm-start experiment.
Compares three initializations on the case14 test set:
  1. Flat start  (Vm=1 pu, Va=0 rad)  -- standard NR baseline
  2. GNN warm-start (use GNN predictions as NR initial values)
  3. True solution perturbed (oracle lower bound on NR difficulty)

Metric: iterations to convergence (||mismatch||_inf < tol), success rate.

Usage:
    python -m models_pinn_2.nr_warmstart \
        --data_dir data/case14_pinn \
        --checkpoint checkpoints/pf_pinn2_known.pt \
        --tol 1e-6 --max_iter 50
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch

from .dataset import PFDatasetPinn, get_train_val_test_splits
from .model import GNNPowerFlow, predict
from torch_geometric.loader import DataLoader as GeoLoader


# ─── Newton-Raphson in NumPy ────────────────────────────────────────────────

def _pq_calc(Vm, Va, G, B):
    """Compute P_calc, Q_calc at every bus."""
    n = len(Vm)
    dVa = Va[:, None] - Va[None, :]          # θ_i - θ_j
    cos_d = np.cos(dVa); sin_d = np.sin(dVa)
    P = Vm * (Vm[None, :] * (G * cos_d + B * sin_d)).sum(axis=1)
    Q = Vm * (Vm[None, :] * (G * sin_d - B * cos_d)).sum(axis=1)
    return P, Q


def _jacobian(Vm, Va, G, B, pq_idx, pv_idx):
    """
    Build the reduced Jacobian for PQ buses (both Va and Vm free)
    and PV buses (only Va free, Vm fixed).
    Standard 4-submatrix polar form.
    """
    n = len(Vm)
    P, Q = _pq_calc(Vm, Va, G, B)

    # Full H, N, M, L matrices (n×n)
    dVa = Va[:, None] - Va[None, :]
    cos_d = np.cos(dVa); sin_d = np.sin(dVa)

    H = np.zeros((n, n))  # ∂P/∂θ
    N = np.zeros((n, n))  # |V|·∂P/∂|V|
    M = np.zeros((n, n))  # ∂Q/∂θ
    L = np.zeros((n, n))  # |V|·∂Q/∂|V|

    for i in range(n):
        for j in range(n):
            if i == j:
                H[i, i] = -Q[i] - B[i, i] * Vm[i]**2
                N[i, i] =  P[i] + G[i, i] * Vm[i]**2
                M[i, i] =  P[i] - G[i, i] * Vm[i]**2
                L[i, i] =  Q[i] - B[i, i] * Vm[i]**2
            else:
                c = Vm[i]*Vm[j]*(G[i,j]*cos_d[i,j]+B[i,j]*sin_d[i,j])
                s = Vm[i]*Vm[j]*(G[i,j]*sin_d[i,j]-B[i,j]*cos_d[i,j])
                H[i, j] =  s
                N[i, j] =  c
                M[i, j] = -c
                L[i, j] =  s

    # Reduced system: PQ buses (Va and Vm), PV buses (Va only)
    free_va = np.concatenate([pq_idx, pv_idx])
    J = np.block([
        [H[np.ix_(free_va, free_va)],  N[np.ix_(free_va, pq_idx)]],
        [M[np.ix_(pq_idx,  free_va)],  L[np.ix_(pq_idx,  pq_idx)]],
    ])
    return J, P, Q


def newton_raphson(G, B, P_spec, Q_spec, slack_idx, pq_idx, pv_idx,
                   Vm_init=None, Va_init=None, tol=1e-6, max_iter=50):
    """
    Polar-form Newton-Raphson.
    Returns: (Vm, Va, n_iter, converged, residuals_per_iter)
    """
    n = G.shape[0]
    Vm = Vm_init.copy() if Vm_init is not None else np.ones(n)
    Va = Va_init.copy() if Va_init is not None else np.zeros(n)

    # Slack bus fixed
    Vm[slack_idx] = Vm_init[slack_idx] if Vm_init is not None else 1.0
    Va[slack_idx] = Va_init[slack_idx] if Va_init is not None else 0.0

    free_va = np.concatenate([pq_idx, pv_idx])
    residuals = []

    for k in range(max_iter):
        P, Q = _pq_calc(Vm, Va, G, B)
        dP = P_spec[free_va] - P[free_va]
        dQ = Q_spec[pq_idx]  - Q[pq_idx]
        mismatch = np.concatenate([dP, dQ])
        res = np.abs(mismatch).max()
        residuals.append(float(res))

        if res < tol:
            return Vm, Va, k + 1, True, residuals

        J, _, _ = _jacobian(Vm, Va, G, B, pq_idx, pv_idx)
        try:
            delta = np.linalg.solve(J, mismatch)
        except np.linalg.LinAlgError:
            return Vm, Va, k + 1, False, residuals

        n_va = len(free_va)
        Va[free_va] += delta[:n_va]
        Vm[pq_idx]  += Vm[pq_idx] * delta[n_va:]

    return Vm, Va, max_iter, False, residuals


# ─── Main experiment ─────────────────────────────────────────────────────────

def run_experiment(data_dir, checkpoint_path, tol=1e-6, max_iter=50, n_samples=None):
    data_dir = Path(data_dir)
    with open(data_dir / "graph_info.pkl", "rb") as f:
        gi = pickle.load(f)

    G_np = gi["Ybus_G"].astype(np.float64)
    B_np = gi["Ybus_B"].astype(np.float64)
    base_mva = float(gi["base_mva"])

    # Load GNN model
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    sc = ckpt["scaler"]
    args = ckpt.get("args", {})
    model = GNNPowerFlow(
        in_channels=5, edge_dim=4,
        hidden_channels=args.get("hidden", 64),
        num_layers=args.get("num_layers", 3),
    )
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    # Test split (same seed as training)
    full_ds = PFDatasetPinn(data_dir, normalize=False)
    _, _, test_idx = get_train_val_test_splits(full_ds, seed=42)
    if n_samples:
        test_idx = test_idx[:n_samples]

    # Normalized dataset for GNN inference (use checkpoint scaler)
    test_ds_n = PFDatasetPinn(data_dir, indices=test_idx, normalize=True, scaler=sc)
    loader_n = GeoLoader(test_ds_n, batch_size=1, shuffle=False)

    # Bus types from first sample
    sample_files = sorted((data_dir / "samples").glob("*.npz"))
    x0 = np.load(sample_files[test_idx[0]])["x"]
    slack_mask_np = x0[:, 3] > 0.5
    slack_idx = np.where(slack_mask_np)[0]
    pq_idx    = np.where(~slack_mask_np)[0]
    pv_idx    = np.array([], dtype=int)

    stats = {"flat": [], "gnn": [], "perturbed": []}

    # Iterate: GNN inference via DataLoader, physical values via direct file access
    for k, (data_n, ti) in enumerate(zip(loader_n, test_idx)):
        # --- Physical values (direct file read, always correct) ---
        s = np.load(sample_files[ti])
        vm_true = s["vm_pu"].astype(np.float64)
        va_true = s["va_degree"].astype(np.float64) * np.pi / 180.0
        p_pu    = s["x"][:, 0].astype(np.float64) / base_mva
        q_pu    = s["x"][:, 1].astype(np.float64) / base_mva

        # --- GNN prediction ---
        with torch.no_grad():
            vm_gnn_n, va_gnn_n = predict(model, data_n)
        vm_gnn = vm_gnn_n.numpy() * sc["vm_std"] + sc["vm_mean"]
        va_gnn = va_gnn_n.numpy() * sc["va_std"] + sc["va_mean"]  # radians
        vm_gnn[slack_idx] = vm_true[slack_idx]
        va_gnn[slack_idx] = va_true[slack_idx]

        # 1. Flat start
        vm_f = np.ones(len(vm_true)); va_f = np.zeros(len(va_true))
        vm_f[slack_idx] = vm_true[slack_idx]; va_f[slack_idx] = va_true[slack_idx]
        _, _, n_flat, ok_flat, res_flat = newton_raphson(
            G_np, B_np, p_pu, q_pu, slack_idx, pq_idx, pv_idx,
            vm_f, va_f, tol=tol, max_iter=max_iter)

        # 2. GNN warm-start
        _, _, n_gnn, ok_gnn, res_gnn = newton_raphson(
            G_np, B_np, p_pu, q_pu, slack_idx, pq_idx, pv_idx,
            vm_gnn.copy(), va_gnn.copy(), tol=tol, max_iter=max_iter)

        # 3. Perturbed true (oracle lower bound)
        vm_pert = np.clip(vm_true + 0.005 * np.random.randn(len(vm_true)), 0.8, 1.2)
        va_pert = va_true + 0.005 * np.random.randn(len(va_true))
        vm_pert[slack_idx] = vm_true[slack_idx]; va_pert[slack_idx] = va_true[slack_idx]
        _, _, n_pert, ok_pert, res_pert = newton_raphson(
            G_np, B_np, p_pu, q_pu, slack_idx, pq_idx, pv_idx,
            vm_pert, va_pert, tol=tol, max_iter=max_iter)

        stats["flat"].append((n_flat, ok_flat, res_flat[0]))
        stats["gnn"].append((n_gnn,  ok_gnn,  res_gnn[0]))
        stats["perturbed"].append((n_pert, ok_pert, res_pert[0]))

    print(f"\n{'='*60}")
    print(f"NR 热启动实验  (tol={tol:.0e}, max_iter={max_iter})")
    print(f"数据集: {data_dir.name}, 测试样本: {len(stats['flat'])}")
    print(f"{'='*60}")
    print(f"{'方式':<22} {'平均迭代数':>10} {'最大迭代':>10} {'收敛率':>8}  {'初始残差(均值)':>16}")
    print(f"{'-'*70}")

    for label, key in [("Flat start (标准NR)", "flat"),
                        ("GNN warm-start",      "gnn"),
                        ("Perturbed true(oracle)","perturbed")]:
        iters = [x[0] for x in stats[key]]
        successes = [x[1] for x in stats[key]]
        init_res = [x[2] for x in stats[key]]
        print(f"{label:<22} {np.mean(iters):>10.2f} {max(iters):>10d} "
              f"{sum(successes)/len(successes)*100:>7.1f}%  {np.mean(init_res):>16.4f}")

    # Speedup
    mean_flat = np.mean([x[0] for x in stats["flat"]])
    mean_gnn  = np.mean([x[0] for x in stats["gnn"]])
    print(f"\nGNN warm-start vs flat start: "
          f"{mean_flat:.2f} → {mean_gnn:.2f} 迭代  "
          f"({(mean_flat-mean_gnn)/mean_flat*100:.1f}% 减少)")

    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",    default="data/case14_pinn")
    p.add_argument("--checkpoint",  default="checkpoints/pf_pinn2_known.pt")
    p.add_argument("--tol",         type=float, default=1e-6)
    p.add_argument("--max_iter",    type=int,   default=50)
    p.add_argument("--n_samples",   type=int,   default=None)
    args = p.parse_args()
    run_experiment(args.data_dir, args.checkpoint, args.tol, args.max_iter, args.n_samples)


if __name__ == "__main__":
    main()
