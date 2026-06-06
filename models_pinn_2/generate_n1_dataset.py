#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate N-1 contingency training samples for topology generalization.

For each base operating condition, randomly disconnects k lines and
re-solves the power flow, producing samples with different topologies.
Each sample embeds its own edge_index and Ybus so the model can train
across varying topologies.

Usage:
    python -m models_pinn_2.generate_n1_dataset \
        --base_data_dir data/case14_pinn \
        --net case14 \
        --output_dir data/case14_pinn_n1 \
        --n_contingencies 2 \
        --max_lines_out 1
"""

import argparse
import logging
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "pandapower") not in sys.path:
    sys.path.insert(0, str(_REPO / "pandapower"))

from pandapower.run import runpp

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw): return it

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _load_net(net_name):
    sys.path.insert(0, str(_REPO))
    from data_generation_pinn.generate_pf_dataset_pinn import load_pandapower_net
    return load_pandapower_net(net_name)


def _extract_topology(net):
    """Extract edge_index, edge_attr, bus_order and Ybus for current net state."""
    sys.path.insert(0, str(_REPO))
    from data_generation_pinn.generate_pf_dataset_pinn import (
        extract_edge_index_and_features, extract_ybus_aligned)
    runpp(net, enforce_q_lims=False)
    ei, ea, bus_order, bus_to_idx = extract_edge_index_and_features(net)
    G, B, base_mva = extract_ybus_aligned(net, bus_order)
    return ei, ea, bus_order, bus_to_idx, G, B, base_mva


def generate_n1_dataset(base_data_dir, net_name, output_dir,
                         n_contingencies=2, max_lines_out=1, seed=0):
    """
    Generate N-k contingency samples from an existing base dataset.

    Args:
        base_data_dir: directory with base case samples (graph_info.pkl + samples/)
        net_name:       pandapower network name (e.g. 'case14')
        output_dir:     output directory for N-1 dataset
        n_contingencies: number of random contingencies per base sample
        max_lines_out:  max lines to disconnect per contingency (1=N-1, 2=N-2)
        seed:           random seed
    """
    base_data_dir = Path(base_data_dir)
    output_dir    = Path(output_dir)
    out_samples   = output_dir / "samples"
    out_samples.mkdir(parents=True, exist_ok=True)

    # Copy base graph_info (used as fallback / reference)
    shutil.copy(base_data_dir / "graph_info.pkl", output_dir / "graph_info.pkl")

    with open(base_data_dir / "graph_info.pkl", "rb") as f:
        base_gi = pickle.load(f)

    net = _load_net(net_name)
    base_loads_p = net.load["p_mw"].values.copy()
    base_loads_q = net.load["q_mvar"].values.copy()
    load_ids = list(net.load.index)
    all_line_ids  = list(net.line[net.line.in_service].index)
    n_lines = len(all_line_ids)

    # Per-bus scheduled generation (fixed across all samples; only loads vary)
    bus_order_base = base_gi["bus_order"]
    bus_to_idx_base = base_gi["bus_to_idx"]
    bus_sched_p = {b: 0.0 for b in bus_order_base}
    bus_sched_q = {b: 0.0 for b in bus_order_base}
    for _, row in net.gen[net.gen.in_service].iterrows():
        if row.bus in bus_sched_p:
            bus_sched_p[row.bus] += row.p_mw
    for _, row in net.sgen[net.sgen.in_service].iterrows():
        if row.bus in bus_sched_p:
            bus_sched_p[row.bus] += row.p_mw
            bus_sched_q[row.bus] += row.get("q_mvar", 0.0)

    # Base total load per bus (for proportional scaling when multiple loads share a bus)
    bus_base_total_p = {}
    bus_base_total_q = {}
    for i, lid in enumerate(load_ids):
        b = net.load.loc[lid, "bus"]
        bus_base_total_p[b] = bus_base_total_p.get(b, 0.0) + base_loads_p[i]
        bus_base_total_q[b] = bus_base_total_q.get(b, 0.0) + base_loads_q[i]

    rng = np.random.RandomState(seed)
    sample_paths = sorted((base_data_dir / "samples").glob("*.npz"))

    # Copy originals first (index starts at 0)
    for sp in sample_paths:
        shutil.copy(sp, out_samples / sp.name)

    logger.info("Generating %d N-%d contingencies per sample (base=%d, lines=%d)",
                n_contingencies, max_lines_out, len(sample_paths), n_lines)

    ok_count = fail_count = 0
    t_idx = len(sample_paths)

    for sp in tqdm(sample_paths, desc="N-1 augment"):
        s = np.load(sp)
        # Recover load operating point from sample's P_inj features.
        # x[:,0] = P_gen - P_load at each bus. Since only loads vary across samples
        # (gen dispatch is fixed), P_load[b] = P_gen_sched[b] - P_inj[b].
        p_inj_s = s["x"][:, 0]
        q_inj_s = s["x"][:, 1]
        bus_target_p = {}
        bus_target_q = {}
        for i, b in enumerate(bus_order_base):
            bus_target_p[b] = max(bus_sched_p.get(b, 0.0) - float(p_inj_s[i]), 0.0)
            bus_target_q[b] = max(bus_sched_q.get(b, 0.0) - float(q_inj_s[i]), 0.0)

        # Set loads for this sample's operating point before generating contingencies
        for i, lid in enumerate(load_ids):
            b = net.load.loc[lid, "bus"]
            total_p = bus_base_total_p.get(b, 0.0)
            total_q = bus_base_total_q.get(b, 0.0)
            if total_p > 1e-6:
                frac = base_loads_p[i] / total_p
                net.load.at[lid, "p_mw"] = bus_target_p.get(b, base_loads_p[i]) * frac
            if total_q > 1e-6:
                frac = base_loads_q[i] / total_q
                net.load.at[lid, "q_mvar"] = bus_target_q.get(b, base_loads_q[i]) * frac

        for _ in range(n_contingencies):
            # Choose random lines to disconnect
            k = rng.randint(1, max_lines_out + 1)
            lines_out = rng.choice(all_line_ids, size=min(k, n_lines - 1), replace=False)

            try:
                # Disconnect selected lines
                for ln in lines_out:
                    net.line.at[ln, "in_service"] = False

                # Re-solve
                runpp(net, enforce_q_lims=False)

                # Extract topology for this contingency
                from data_generation_pinn.generate_pf_dataset_pinn import (
                    extract_edge_index_and_features, extract_ybus_aligned,
                    _build_sample_from_net)

                ei, ea, bus_order, bus_to_idx = extract_edge_index_and_features(net)
                G, B, bm = extract_ybus_aligned(net, bus_order)
                x, y = _build_sample_from_net(net, bus_order, ei, bus_to_idx)

                # Save with per-sample topology embedded
                np.savez_compressed(
                    out_samples / f"{t_idx:05d}.npz",
                    x=x, vm_pu=y["vm_pu"], va_degree=y["va_degree"],
                    p_from_mw=y["p_from_mw"], p_to_mw=y["p_to_mw"],
                    q_from_mvar=y["q_from_mvar"],
                    loading_percent=y["loading_percent"],
                    time_step=t_idx,
                    # Per-sample topology (differs from base)
                    edge_index=ei.astype(np.int32),
                    edge_attr=ea.astype(np.float32),
                    Ybus_G=G, Ybus_B=B,
                    lines_out=np.array(lines_out, dtype=np.int32),
                )
                ok_count += 1
                t_idx += 1
            except Exception as e:
                fail_count += 1
                logger.debug("Contingency failed: %s", e)
            finally:
                # Restore all lines
                for ln in lines_out:
                    net.line.at[ln, "in_service"] = True

    logger.info("Done: %d base + %d N-1 = %d total  (%d failed)",
                len(sample_paths), ok_count, len(sample_paths) + ok_count, fail_count)
    return output_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_data_dir", required=True)
    p.add_argument("--net",           required=True)
    p.add_argument("--output_dir",    default=None)
    p.add_argument("--n_contingencies", type=int, default=2)
    p.add_argument("--max_lines_out",   type=int, default=1)
    p.add_argument("--seed",            type=int, default=0)
    args = p.parse_args()

    out = args.output_dir or (Path(args.base_data_dir).parent /
                               (Path(args.base_data_dir).name + "_n1"))
    generate_n1_dataset(args.base_data_dir, args.net, out,
                        args.n_contingencies, args.max_lines_out, args.seed)


if __name__ == "__main__":
    main()
