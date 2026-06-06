#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Add mask_G, mask_B to graph_info for ybus_mode=partial.
Creates a copy of graph_info with random learnable elements.
By default, learn_ratio is applied to "effective" (non-zero) entries of Ybus, and
the mask is made symmetric (i,j) <-> (j,i) to respect Ybus symmetry.

Usage:
    python -m gnn_pinn.models_pinn_2.add_ybus_mask --data_dir gnn_pinn/data/case14_pinn --learn_ratio 0.3 --output graph_info_partial.pkl
"""

import argparse
import pickle
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Add Ybus mask to graph_info for partial mode")
    parser.add_argument("--data_dir", default="gnn_pinn/data/case14_pinn")
    parser.add_argument("--learn_ratio", type=float, default=0.3,
                        help="Fraction of elements to learn (0-1)")
    parser.add_argument("--only_effective", action="store_true", default=True,
                        help="Sample only from effective (non-zero) Ybus entries (default True)")
    parser.add_argument("--all_entries", action="store_false", dest="only_effective",
                        help="Sample from all n*n entries (including zeros)")
    parser.add_argument("--symmetric", action="store_true", default=True,
                        help="Make mask symmetric (default True)")
    parser.add_argument("--no_symmetric", action="store_false", dest="symmetric",
                        help="Do not enforce symmetry in mask")
    parser.add_argument("--exclude_diagonal", action="store_true", default=False,
                        help="Exclude diagonal entries from candidates")
    parser.add_argument("--eps", type=float, default=1e-9,
                        help="Threshold for treating an entry as non-zero/effective")
    parser.add_argument("--output", default=None,
                        help="Output path; if None, overwrites graph_info.pkl in data_dir")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    with open(data_dir / "graph_info.pkl", "rb") as f:
        graph_info = pickle.load(f)

    if "Ybus_G" not in graph_info or "Ybus_B" not in graph_info:
        raise KeyError("graph_info must contain Ybus_G, Ybus_B")

    G = graph_info["Ybus_G"]
    B = graph_info["Ybus_B"]
    n = G.shape[0]

    np.random.seed(args.seed)
    if not (0.0 <= args.learn_ratio <= 1.0):
        raise ValueError("--learn_ratio must be in [0, 1]")

    G = np.asarray(G, dtype=np.float32)
    B = np.asarray(B, dtype=np.float32)

    if args.only_effective:
        effective = (np.abs(G) > args.eps) | (np.abs(B) > args.eps)
    else:
        effective = np.ones((n, n), dtype=bool)

    if args.exclude_diagonal:
        np.fill_diagonal(effective, False)

    mask = np.zeros((n, n), dtype=np.float32)

    if args.symmetric:
        # Sample from upper-triangular (including diagonal), then mirror.
        upper = np.triu(effective, k=0).astype(bool)
        cand = np.argwhere(upper)
        n_cand = cand.shape[0]
        n_pick = int(round(n_cand * args.learn_ratio))
        if n_cand == 0:
            raise ValueError("No candidate entries to sample from (check eps/exclude_diagonal).")
        pick_idx = np.random.choice(n_cand, size=max(n_pick, 0), replace=False) if n_pick > 0 else np.array([], dtype=int)
        for (i, j) in cand[pick_idx]:
            mask[i, j] = 1.0
            mask[j, i] = 1.0
    else:
        cand = np.argwhere(effective)
        n_cand = cand.shape[0]
        n_pick = int(round(n_cand * args.learn_ratio))
        if n_cand == 0:
            raise ValueError("No candidate entries to sample from (check eps/exclude_diagonal).")
        pick_idx = np.random.choice(n_cand, size=max(n_pick, 0), replace=False) if n_pick > 0 else np.array([], dtype=int)
        for (i, j) in cand[pick_idx]:
            mask[i, j] = 1.0

    mask_G = mask.astype(np.float32)
    mask_B = mask.astype(np.float32)

    graph_info["mask_G"] = mask_G
    graph_info["mask_B"] = mask_B

    out_path = Path(args.output) if args.output else data_dir / "graph_info.pkl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(graph_info, f)
    eff_count = int(effective.sum())
    picked = int(mask.sum())
    print(
        f"Saved graph_info with mask to {out_path} "
        f"(learn_ratio={args.learn_ratio}, only_effective={args.only_effective}, "
        f"symmetric={args.symmetric}, exclude_diagonal={args.exclude_diagonal}, "
        f"effective_count={eff_count}, picked_count={picked})"
    )


if __name__ == "__main__":
    main()
