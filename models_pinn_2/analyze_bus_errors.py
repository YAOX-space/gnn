#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Analyze which bus indices contribute to horizontal bands in Va scatter.
Run: python -m gnn_pinn.models.analyze_bus_errors
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from .dataset import PFDataset
from .model import GNNPowerFlow, predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="gnn_pinn/data/case14_timeseries")
    parser.add_argument("--model_path", default="gnn_pinn/checkpoints/pf_gnn.pt")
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

    dataset = PFDataset(
        args.data_dir,
        normalize=True,
        scaler=ckpt["scaler"],
    )
    scaler = ckpt["scaler"]
    rad2deg = 180.0 / np.pi

    n_buses = dataset.graph_info["n_buses"]
    n_samples = min(50, len(dataset))

    # Per bus: collect (true_va, pred_va) across samples
    va_true_per_bus = [[] for _ in range(n_buses)]
    va_pred_per_bus = [[] for _ in range(n_buses)]
    slack_per_bus = [None] * n_buses

    for i in range(n_samples):
        d = dataset[i]
        vp, vap = predict(model, d, device)
        va_true_deg = (d.y_va * scaler["va_std"] + scaler["va_mean"]) * rad2deg
        va_pred_deg = (vap * scaler["va_std"] + scaler["va_mean"]) * rad2deg
        slack_mask = d.x[:, 3] > 0.5
        for b in range(n_buses):
            va_true_per_bus[b].append(va_true_deg[b].item())
            va_pred_per_bus[b].append(va_pred_deg[b].item())
            if slack_per_bus[b] is None:
                slack_per_bus[b] = bool(slack_mask[b].item())

    print("=" * 70)
    print("Va 水平条带分析：各节点预测值分布")
    print("=" * 70)
    print("水平条带 = 预测值几乎不随样本变化（std很小）的节点")
    print()

    rows = []
    for b in range(n_buses):
        pt = np.array(va_pred_per_bus[b])
        tt = np.array(va_true_per_bus[b])
        mean_pred = pt.mean()
        std_pred = pt.std()
        mean_true = tt.mean()
        std_true = tt.std()
        mae = np.abs(pt - tt).mean()
        slack = "slack" if slack_per_bus[b] else "PQ"
        rows.append((b, slack, mean_pred, std_pred, mean_true, std_true, mae))

    # 按预测值均值排序，便于看出水平条带的顺序
    rows.sort(key=lambda r: r[2])

    print(f"{'节点':>4} {'类型':>6} {'预测均值(°)':>12} {'预测std':>10} {'真实均值(°)':>12} {'真实std':>10} {'MAE':>8}")
    print("-" * 70)
    for b, slack, mp, sp, mt, st, mae in rows:
        print(f"{b:4d} {slack:>6} {mp:12.3f} {sp:10.4f} {mt:12.3f} {st:10.4f} {mae:8.4f}")

    print()
    print("水平条带对应的节点（预测值 std 最小的节点 = 预测几乎恒定）：")
    by_std = sorted(rows, key=lambda r: r[3])
    for b, slack, mp, sp, mt, st, mae in by_std[:5]:
        print(f"  节点 {b} ({slack}): 预测均值={mp:.2f}°, std={sp:.4f}")
    print()
    print("预测值 std 最大的节点（预测随负荷变化较大）：")
    for b, slack, mp, sp, mt, st, mae in by_std[-5:][::-1]:
        print(f"  节点 {b} ({slack}): 预测均值={mp:.2f}°, std={sp:.4f}")


if __name__ == "__main__":
    main()
