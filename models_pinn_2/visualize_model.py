#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Visualize PINN power flow model predictions.

Usage:
    python -m gnn_pinn.models_pinn.visualize_model --data_dir gnn_pinn/data/case14_pinn --model_path gnn_pinn/checkpoints/pf_pinn.pt
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch

from .dataset import PFDatasetPinn
from .model import GNNPowerFlow, predict


def build_graph(edge_index):
    """Build NetworkX graph from edge_index."""
    G = nx.Graph()
    n_nodes = int(edge_index.max()) + 1
    G.add_nodes_from(range(n_nodes))
    for i in range(edge_index.shape[1]):
        u, v = int(edge_index[0, i]), int(edge_index[1, i])
        G.add_edge(u, v)
    return G


def visualize_pred_vs_true(
    graph_info, vm_true, vm_pred, va_true, va_pred, output_path=None
):
    """Plot topology: True vs Predicted Vm side by side."""
    edge_index = graph_info["edge_index"]
    G = build_graph(edge_index)
    pos = nx.kamada_kawai_layout(G) if len(G.nodes) <= 30 else nx.spring_layout(G, seed=42)

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))

    vm_true_np = vm_true if isinstance(vm_true, np.ndarray) else vm_true.cpu().numpy()
    vm_pred_np = vm_pred if isinstance(vm_pred, np.ndarray) else vm_pred.cpu().numpy()
    va_true_np = va_true if isinstance(va_true, np.ndarray) else va_true.cpu().numpy()
    va_pred_np = va_pred if isinstance(va_pred, np.ndarray) else va_pred.cpu().numpy()

    vmin_vm, vmax_vm = 0.95, 1.08
    for ax, vm, title in [
        (axes[0, 0], vm_true_np, "True Vm (p.u.)"),
        (axes[0, 1], vm_pred_np, "Predicted Vm (p.u.)"),
    ]:
        nc = nx.draw_networkx_nodes(G, pos, node_color=vm, node_size=300, cmap="RdYlGn", vmin=vmin_vm, vmax=vmax_vm, ax=ax)
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.6)
        nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
        plt.colorbar(nc, ax=ax)
        ax.set_title(title)
        ax.axis("off")

    vmin_va, vmax_va = va_true_np.min() - 2, va_true_np.max() + 2
    for ax, va, title in [
        (axes[1, 0], va_true_np, "True Va (deg)"),
        (axes[1, 1], va_pred_np, "Predicted Va (deg)"),
    ]:
        nc = nx.draw_networkx_nodes(G, pos, node_color=va, node_size=300, cmap="coolwarm", vmin=vmin_va, vmax=vmax_va, ax=ax)
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.6)
        nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
        plt.colorbar(nc, ax=ax)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=120, bbox_inches="tight")
        print(f"Saved {output_path}")
    plt.close()


def visualize_scatter(vm_true, vm_pred, va_true, va_pred, output_path=None):
    """Scatter: predicted vs true Vm and Va."""
    vm_true_np = vm_true.cpu().numpy() if torch.is_tensor(vm_true) else np.array(vm_true)
    vm_pred_np = vm_pred.cpu().numpy() if torch.is_tensor(vm_pred) else np.array(vm_pred)
    va_true_np = va_true.cpu().numpy() if torch.is_tensor(va_true) else np.array(va_true)
    va_pred_np = va_pred.cpu().numpy() if torch.is_tensor(va_pred) else np.array(va_pred)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    ax = axes[0]
    ax.scatter(vm_true_np, vm_pred_np, alpha=0.6, s=20)
    lo, hi = vm_true_np.min(), vm_true_np.max()
    ax.plot([lo, hi], [lo, hi], "k--", lw=2, label="y=x")
    ax.set_xlabel("True Vm (p.u.)")
    ax.set_ylabel("Predicted Vm (p.u.)")
    ax.set_title("Voltage Magnitude")
    ax.legend()
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.scatter(va_true_np, va_pred_np, alpha=0.6, s=20)
    lo, hi = va_true_np.min(), va_true_np.max()
    ax.plot([lo, hi], [lo, hi], "k--", lw=2, label="y=x")
    ax.set_xlabel("True Va (deg)")
    ax.set_ylabel("Predicted Va (deg)")
    ax.set_title("Voltage Angle")
    ax.legend()
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=120, bbox_inches="tight")
        print(f"Saved {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize PINN power flow model")
    parser.add_argument("--data_dir", default="gnn_pinn/data/case14_pinn")
    parser.add_argument("--model_path", default="gnn_pinn/checkpoints/pf_pinn.pt")
    parser.add_argument("--sample_idx", type=int, default=0)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--format", default="png", choices=["png", "pdf"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.model_path, map_location=device)
    model = GNNPowerFlow(
        in_channels=5,
        edge_dim=4,
        hidden_channels=ckpt.get("args", {}).get("hidden", 64),
        num_layers=ckpt.get("args", {}).get("num_layers", 3),
    )
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    dataset = PFDatasetPinn(
        args.data_dir,
        normalize=True,
        scaler=ckpt["scaler"],
    )
    sample_idx = min(args.sample_idx, len(dataset) - 1)
    data = dataset[sample_idx]

    vm_pred, va_pred = predict(model, data, device)
    vm_true = data.y_vm
    va_true = data.y_va

    scaler = ckpt["scaler"]
    rad2deg = 180.0 / np.pi
    vm_true_orig = vm_true * scaler["vm_std"] + scaler["vm_mean"]
    va_true_orig = (va_true * scaler["va_std"] + scaler["va_mean"]) * rad2deg
    vm_pred_orig = vm_pred * scaler["vm_std"] + scaler["vm_mean"]
    va_pred_orig = (va_pred * scaler["va_std"] + scaler["va_mean"]) * rad2deg

    out_dir = Path(args.output_dir) if args.output_dir else Path(args.data_dir) / "model_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = args.format

    graph_info = dataset.graph_info
    visualize_pred_vs_true(
        graph_info,
        vm_true_orig, vm_pred_orig,
        va_true_orig, va_pred_orig,
        output_path=out_dir / f"pred_vs_true_sample{sample_idx}.{fmt}",
    )

    vm_all_true, vm_all_pred, va_all_true, va_all_pred = [], [], [], []
    for i in range(min(len(dataset), 50)):
        d = dataset[i]
        vp, vap = predict(model, d, device)
        vm_all_true.append(d.y_vm * scaler["vm_std"] + scaler["vm_mean"])
        va_all_true.append((d.y_va * scaler["va_std"] + scaler["va_mean"]) * rad2deg)
        vm_all_pred.append(vp * scaler["vm_std"] + scaler["vm_mean"])
        va_all_pred.append((vap * scaler["va_std"] + scaler["va_mean"]) * rad2deg)
    vm_all_true = torch.cat(vm_all_true)
    vm_all_pred = torch.cat(vm_all_pred)
    va_all_true = torch.cat(va_all_true)
    va_all_pred = torch.cat(va_all_pred)

    visualize_scatter(
        vm_all_true, vm_all_pred, va_all_true, va_all_pred,
        output_path=out_dir / f"scatter_pred_vs_true.{fmt}",
    )
    print(f"Figures saved to {out_dir}")
    return out_dir


def run_visualization(data_dir, model_path, output_dir=None, sample_idx=0, fmt="png"):
    """Run visualization programmatically. Returns output directory."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_path, map_location=device)
    model = GNNPowerFlow(
        in_channels=5,
        edge_dim=4,
        hidden_channels=ckpt.get("args", {}).get("hidden", 64),
        num_layers=ckpt.get("args", {}).get("num_layers", 3),
    )
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    dataset = PFDatasetPinn(
        str(data_dir),
        normalize=True,
        scaler=ckpt["scaler"],
        ybus_mode=ckpt.get("args", {}).get("ybus_mode", "known"),
    )
    sample_idx = min(sample_idx, len(dataset) - 1)
    data = dataset[sample_idx]

    vm_pred, va_pred = predict(model, data, device)
    vm_true = data.y_vm
    va_true = data.y_va

    scaler = ckpt["scaler"]
    rad2deg = 180.0 / np.pi
    vm_true_orig = vm_true * scaler["vm_std"] + scaler["vm_mean"]
    va_true_orig = (va_true * scaler["va_std"] + scaler["va_mean"]) * rad2deg
    vm_pred_orig = vm_pred * scaler["vm_std"] + scaler["vm_mean"]
    va_pred_orig = (va_pred * scaler["va_std"] + scaler["va_mean"]) * rad2deg

    out_dir = Path(output_dir) if output_dir else Path(data_dir) / "model_figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    graph_info = dataset.graph_info
    visualize_pred_vs_true(
        graph_info,
        vm_true_orig, vm_pred_orig,
        va_true_orig, va_pred_orig,
        output_path=out_dir / f"pred_vs_true_sample{sample_idx}.{fmt}",
    )

    vm_all_true, vm_all_pred, va_all_true, va_all_pred = [], [], [], []
    for i in range(min(len(dataset), 50)):
        d = dataset[i]
        vp, vap = predict(model, d, device)
        vm_all_true.append(d.y_vm * scaler["vm_std"] + scaler["vm_mean"])
        va_all_true.append((d.y_va * scaler["va_std"] + scaler["va_mean"]) * rad2deg)
        vm_all_pred.append(vp * scaler["vm_std"] + scaler["vm_mean"])
        va_all_pred.append((vap * scaler["va_std"] + scaler["va_mean"]) * rad2deg)
    vm_all_true = torch.cat(vm_all_true)
    vm_all_pred = torch.cat(vm_all_pred)
    va_all_true = torch.cat(va_all_true)
    va_all_pred = torch.cat(va_all_pred)

    visualize_scatter(
        vm_all_true, vm_all_pred, va_all_true, va_all_pred,
        output_path=out_dir / f"scatter_pred_vs_true.{fmt}",
    )
    return out_dir


if __name__ == "__main__":
    main()
