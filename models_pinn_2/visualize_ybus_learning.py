#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Visualize how Ybus is learned over training using saved ybus_history snapshots.

Outputs into checkpoints/figures/<model_stem>/ by default.

Usage:
  python -m gnn_pinn.models_pinn_2.visualize_ybus_learning \
    --data_dir gnn_pinn/data/case14_pinn \
    --history_dir gnn_pinn/checkpoints/ybus_history/pf_pinn2_unknown \
    --output_dir gnn_pinn/checkpoints/figures/pf_pinn2_unknown
"""

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_true_ybus(data_dir: Path):
    with open(data_dir / "graph_info.pkl", "rb") as f:
        graph_info = pickle.load(f)
    if "Ybus_G" not in graph_info or "Ybus_B" not in graph_info:
        raise KeyError("graph_info must contain Ybus_G and Ybus_B.")
    return np.asarray(graph_info["Ybus_G"]), np.asarray(graph_info["Ybus_B"])


def _load_history(history_dir: Path):
    files = sorted(history_dir.glob("ybus_epoch*.npz"))
    if not files:
        raise FileNotFoundError(f"No ybus history files in {history_dir}")
    epochs, Gs, Bs = [], [], []
    for p in files:
        d = np.load(p)
        epochs.append(int(d["epoch"]))
        Gs.append(d["G"])
        Bs.append(d["B"])
    return np.array(epochs), Gs, Bs


def _fro_norm(M):
    return float(np.linalg.norm(M.reshape(-1), ord=2))


def main():
    parser = argparse.ArgumentParser(description="Visualize Ybus learning trajectory")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--history_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    history_dir = Path(args.history_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    save_ybus_learning_figures(data_dir, history_dir, out_dir)
    print(f"Saved Ybus learning figures to {out_dir}")


def save_ybus_learning_figures(data_dir: Path, history_dir: Path, out_dir: Path):
    G_true, B_true = _load_true_ybus(data_dir)
    epochs, Gs, Bs = _load_history(history_dir)

    # 1) Error curves over epochs
    G_err = np.array([_fro_norm(G - G_true) for G in Gs])
    B_err = np.array([_fro_norm(B - B_true) for B in Bs])
    fig, ax = plt.subplots(1, 1, figsize=(7, 4))
    ax.plot(epochs, G_err, label="||G_learned - G_true||_F")
    ax.plot(epochs, B_err, label="||B_learned - B_true||_F")
    ax.set_xlabel("epoch")
    ax.set_ylabel("Frobenius error")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "05_ybus_error_curve.png", dpi=140, bbox_inches="tight")
    plt.close()

    # 2) Heatmaps: true vs initial vs final and delta
    G0, B0 = Gs[0], Bs[0]
    Gf, Bf = Gs[-1], Bs[-1]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    mats = [
        (G_true, "G true"), (G0, "G init"), (Gf, "G final"), (Gf - G0, "G (final-init)"),
        (B_true, "B true"), (B0, "B init"), (Bf, "B final"), (Bf - B0, "B (final-init)"),
    ]
    for ax, (M, title) in zip(axes.reshape(-1), mats):
        im = ax.imshow(M, cmap="RdBu_r", aspect="equal")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_dir / "06_ybus_init_final_delta.png", dpi=140, bbox_inches="tight")
    plt.close()

    # 3) True vs final learned (same as 03 but placed here too)
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for ax, M, title in [
        (axes[0, 0], G_true, "True G"),
        (axes[0, 1], Gf, "Learned G (final)"),
        (axes[1, 0], B_true, "True B"),
        (axes[1, 1], Bf, "Learned B (final)"),
    ]:
        im = ax.imshow(M, cmap="RdBu_r", aspect="equal")
        plt.colorbar(im, ax=ax)
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_dir / "03_Ybus_learned_vs_true.png", dpi=140, bbox_inches="tight")
    plt.close()



if __name__ == "__main__":
    main()

