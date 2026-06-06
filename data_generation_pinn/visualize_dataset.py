#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Visualize GNN power flow dataset.

Usage:
    python visualize_dataset.py --data_dir gnn_pinn/data/case14_timeseries
    python visualize_dataset.py --data_dir gnn_pinn/data/case33bw_timeseries --sample_idx 5
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pickle


def load_dataset(data_dir):
    """Load graph info and a sample."""
    data_dir = Path(data_dir)
    with open(data_dir / "graph_info.pkl", "rb") as f:
        graph_info = pickle.load(f)
    return graph_info, data_dir / "samples"


def build_graph(edge_index, bus_order):
    """Build NetworkX graph from edge_index."""
    G = nx.Graph()
    G.add_nodes_from(range(len(bus_order)))
    for i in range(edge_index.shape[1]):
        u, v = int(edge_index[0, i]), int(edge_index[1, i])
        G.add_edge(u, v)
    return G


def visualize_topology(graph_info, sample_path, output_path=None):
    """Plot network topology with voltage and loading as colors."""
    edge_index = graph_info["edge_index"]
    bus_order = graph_info["bus_order"]
    G = build_graph(edge_index, bus_order)

    # Layout
    pos = nx.spring_layout(G, seed=42, k=2)
    if len(bus_order) <= 20:
        pos = nx.kamada_kawai_layout(G)

    sample = np.load(sample_path)
    vm = sample["vm_pu"]
    loading = sample["loading_percent"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Voltage magnitude
    ax = axes[0]
    nc = nx.draw_networkx_nodes(
        G, pos, node_color=vm, node_size=300, cmap="RdYlGn",
        vmin=0.95, vmax=1.05, ax=ax
    )
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.6)
    nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
    plt.colorbar(nc, ax=ax, label="Vm (p.u.)")
    ax.set_title("Voltage Magnitude")
    ax.axis("off")

    # Right: Line loading (edge width + color)
    ax = axes[1]
    edge_widths = np.clip(loading / 50, 0.5, 5)
    edge_colors = np.clip(loading / 100, 0, 1)
    nc = nx.draw_networkx_nodes(G, pos, node_color="lightgray", node_size=300, ax=ax)
    ec = nx.draw_networkx_edges(
        G, pos, width=edge_widths, edge_color=edge_colors,
        edge_cmap=plt.cm.YlOrRd, edge_vmin=0, edge_vmax=1, ax=ax
    )
    nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
    plt.colorbar(ec, ax=ax, label="Loading %")
    ax.set_title("Line Loading")
    ax.axis("off")

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=120, bbox_inches="tight")
        print(f"Saved {output_path}")
    else:
        plt.show()
    plt.close()


def visualize_timeseries(samples_dir, n_show=8, output_path=None):
    """Plot time series of selected variables across samples."""
    samples_dir = Path(samples_dir)
    files = sorted(samples_dir.glob("*.npz"))[:n_show]
    if not files:
        print("No samples found")
        return

    vm_all = []
    p_from_all = []
    for f in files:
        d = np.load(f)
        vm_all.append(d["vm_pu"])
        p_from_all.append(d["p_from_mw"])
    vm_all = np.array(vm_all)  # [n_samples, n_buses]
    p_from_all = np.array(p_from_all)  # [n_samples, n_edges]

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    # Voltage over time
    ax = axes[0]
    for b in range(min(5, vm_all.shape[1])):
        ax.plot(vm_all[:, b], label=f"Bus {b}", alpha=0.8)
    ax.set_ylabel("Vm (p.u.)")
    ax.set_title("Voltage Magnitude (first 5 buses)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Line power over time
    ax = axes[1]
    for e in range(min(5, p_from_all.shape[1])):
        ax.plot(p_from_all[:, e], label=f"Line {e}", alpha=0.8)
    ax.set_xlabel("Time step")
    ax.set_ylabel("P_from (MW)")
    ax.set_title("Line Power Flow (first 5 lines)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=120, bbox_inches="tight")
        print(f"Saved {output_path}")
    else:
        plt.show()
    plt.close()


def visualize_node_features(sample_path, output_path=None):
    """Show node feature distributions (P, Q, bus type)."""
    d = np.load(sample_path)
    x = d["x"]  # [n_buses, 5]: P, Q, vn_norm, slack, pq

    fig, axes = plt.subplots(2, 2, figsize=(8, 6))

    ax = axes[0, 0]
    ax.bar(range(len(x)), x[:, 0], color="steelblue", alpha=0.8)
    ax.set_xlabel("Bus")
    ax.set_ylabel("P injection (MW)")
    ax.set_title("Active Power Injection")

    ax = axes[0, 1]
    ax.bar(range(len(x)), x[:, 1], color="coral", alpha=0.8)
    ax.set_xlabel("Bus")
    ax.set_ylabel("Q injection (MVar)")
    ax.set_title("Reactive Power Injection")

    ax = axes[1, 0]
    bus_types = ["PQ"] * len(x)
    slack_idx = np.where(x[:, 3] > 0.5)[0]
    for i in slack_idx:
        bus_types[i] = "Slack"
    colors = ["#2ecc71" if t == "Slack" else "#3498db" for t in bus_types]
    ax.bar(range(len(x)), [1] * len(x), color=colors, alpha=0.8)
    ax.set_xlabel("Bus")
    ax.set_title("Bus Type (Slack vs PQ)")

    ax = axes[1, 1]
    ax.bar(range(len(d["vm_pu"])), d["vm_pu"], color="mediumseagreen", alpha=0.8)
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.7)
    ax.set_xlabel("Bus")
    ax.set_ylabel("Vm (p.u.)")
    ax.set_title("Voltage Magnitude (labels)")

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=120, bbox_inches="tight")
        print(f"Saved {output_path}")
    else:
        plt.show()
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize GNN power flow dataset")
    parser.add_argument(
        "--data_dir",
        default="gnn_pinn/data/case14_timeseries",
        help="Dataset directory (with graph_info.pkl and samples/)",
    )
    parser.add_argument(
        "--sample_idx",
        type=int,
        default=0,
        help="Sample index to visualize",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Directory to save figures (default: show only)",
    )
    parser.add_argument(
        "--format",
        default="pdf",
        choices=["pdf", "png"],
        help="Output figure format",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Generate all visualizations",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not (data_dir / "graph_info.pkl").exists():
        print(f"Dataset not found: {data_dir}")
        return

    graph_info, samples_dir = load_dataset(data_dir)
    samples = sorted(samples_dir.glob("*.npz"))
    if not samples:
        print("No samples found")
        return

    idx = min(args.sample_idx, len(samples) - 1)
    sample_path = samples[idx]

    out_dir = Path(args.output_dir) if args.output_dir else None
    fmt = args.format
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Dataset: {data_dir}")
    print(f"  Buses: {graph_info['n_buses']}, Edges: {graph_info['n_edges']}")
    print(f"  Samples: {len(samples)}")
    print(f"  Visualizing sample {idx}")

    # 1. Topology + voltage + loading
    out1 = out_dir / f"topology.{fmt}" if out_dir else None
    visualize_topology(graph_info, sample_path, out1)

    if args.all:
        # 2. Timeseries
        out2 = out_dir / f"timeseries.{fmt}" if out_dir else None
        visualize_timeseries(samples_dir, n_show=min(50, len(samples)), output_path=out2)
        # 3. Node features
        out3 = out_dir / f"node_features.{fmt}" if out_dir else None
        visualize_node_features(sample_path, out3)


if __name__ == "__main__":
    main()
