#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
可视化 unknown/partial：learned Ybus vs true Ybus 的对比图（03_Ybus_learned_vs_true.png）。

用法:
  python -m gnn_pinn.models_pinn_2.visualize_unknown --data_dir gnn_pinn/data/case14_pinn --checkpoint gnn_pinn/checkpoints/pf_pinn2_unknown.pt
  python -m gnn_pinn.models_pinn_2.visualize_unknown --data_dir gnn_pinn/data/case14_pinn_partial --checkpoint gnn_pinn/checkpoints/pf_pinn2_partial.pt

输出: 仅生成 03_Ybus_learned_vs_true.png（默认目录 gnn_pinn/checkpoints/figures/unknown_implementation/）
"""

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def _learned_ybus_from_ckpt(state, edge_index, n_buses):
    # unknown: per-edge parameters
    if "G_edge" in state and "B_edge" in state:
        from .ybus_param import _build_ybus_from_edges

        G_edge = state["G_edge"].numpy()
        B_edge = state["B_edge"].numpy()
        ei = torch.from_numpy(edge_index).long()
        ge = torch.from_numpy(G_edge).float()
        be = torch.from_numpy(B_edge).float()
        G_learned, B_learned = _build_ybus_from_edges(ei, ge, be, n_buses)
        return G_learned.numpy(), B_learned.numpy(), "unknown"

    # partial: masked learnable full-matrix parameters
    if all(k in state for k in ["G_fixed", "B_fixed", "mask_G", "mask_B", "G_param", "B_param"]):
        G_fixed = state["G_fixed"].numpy()
        B_fixed = state["B_fixed"].numpy()
        mask_G = state["mask_G"].numpy()
        mask_B = state["mask_B"].numpy()
        G_param = state["G_param"].numpy()
        B_param = state["B_param"].numpy()
        G_learned = G_fixed * (1 - mask_G) + G_param * mask_G
        B_learned = B_fixed * (1 - mask_B) + B_param * mask_B
        return G_learned, B_learned, "partial"

    raise KeyError("Unsupported ybus_param state: expected unknown (G_edge/B_edge) or partial (G_fixed/mask/G_param...).")


def save_ybus_learned_vs_true(data_dir, checkpoint, output_dir=None):
    data_dir = Path(data_dir)
    with open(data_dir / "graph_info.pkl", "rb") as f:
        graph_info = pickle.load(f)

    if "Ybus_G" not in graph_info or "Ybus_B" not in graph_info:
        raise KeyError("graph_info must contain Ybus_G and Ybus_B to compare learned vs true.")

    edge_index = graph_info["edge_index"]
    if hasattr(edge_index, "numpy"):
        edge_index = edge_index.numpy()
    edge_index = np.asarray(edge_index)
    n_buses = graph_info["n_buses"]

    out_dir = Path(output_dir) if output_dir else Path("gnn_pinn/checkpoints/figures/unknown_implementation")
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(checkpoint, map_location="cpu")
    if "ybus_param" not in ckpt:
        raise KeyError("Checkpoint has no ybus_param.")
    state = ckpt["ybus_param"]

    G_learned, B_learned, mode = _learned_ybus_from_ckpt(state, edge_index, n_buses)
    G_true = np.asarray(graph_info["Ybus_G"])
    B_true = np.asarray(graph_info["Ybus_B"])

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for ax, M, title in [
        (axes[0, 0], G_true, "True G (Ybus real)"),
        (axes[0, 1], G_learned, "Learned G"),
        (axes[1, 0], B_true, "True B (Ybus imag)"),
        (axes[1, 1], B_learned, "Learned B"),
    ]:
        im = ax.imshow(M, cmap="RdBu_r", aspect="equal")
        plt.colorbar(im, ax=ax)
        ax.set_title(title)
    plt.suptitle(f"{mode}: learned Ybus vs true Ybus")
    plt.tight_layout()
    out_path = out_dir / "03_Ybus_learned_vs_true.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Visualize learned Ybus vs true Ybus (unknown/partial)")
    parser.add_argument("--data_dir", default="gnn_pinn/data/case14_pinn")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint (must contain ybus_param)")
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()
    save_ybus_learned_vs_true(args.data_dir, args.checkpoint, args.output_dir)


if __name__ == "__main__":
    main()
