#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate power flow dataset from pandapower for GNN training.

Uses pandapower timeseries to run AC power flow with time-varying loads,
then exports graph structure, node/edge features, and labels in GNN-friendly format.

Usage:
    python generate_pf_dataset.py --net case14 --n_timesteps 100
    python generate_pf_dataset.py --net case33bw --n_timesteps 8760 --output_dir data/case33bw

Output:
    <output_dir>/graph_info.pkl  - edge_index, edge_attr, bus_order, bus_to_idx
    <output_dir>/samples/00000.npz, ... - x, vm_pu, va_degree, p_from_mw, q_from_mvar, loading_percent
"""

import os
import sys
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, desc="", **kwargs):
        return iterable

# Add pandapower to path
_SCRIPT_DIR = Path(__file__).resolve().parent
_PANDAPOWER_ROOT = _SCRIPT_DIR.parent / "pandapower"
if str(_PANDAPOWER_ROOT) not in sys.path:
    sys.path.insert(0, str(_PANDAPOWER_ROOT))

import pandapower as pp
from pandapower.run import runpp
from pandapower.control import ConstControl
from pandapower.timeseries import DFData, OutputWriter, run_timeseries
from pandapower.topology import create_nxgraph

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# --- Load profile generation ---

def create_load_profiles(net, n_timesteps=8760, seed=42):
    """
    Create synthetic load profiles (daily pattern + noise) for all loads.
    Returns DataFrame with columns like 'load_0_p', 'load_0_q', ... for each load.
    """
    np.random.seed(seed)
    profiles = pd.DataFrame()

    for idx in net.load.index:
        bus = net.load.loc[idx, "bus"]
        p_base = net.load.loc[idx, "p_mw"]
        q_base = net.load.loc[idx, "q_mvar"]

        # Daily pattern: 0.6 + 0.4 * sin(2*pi * hour/24) + noise
        hours = np.arange(n_timesteps) % 24
        daily = 0.6 + 0.4 * np.sin(2 * np.pi * hours / 24)
        noise = 0.1 * np.random.randn(n_timesteps)
        scale = np.clip(daily + noise, 0.3, 1.3)

        profiles[f"load_{idx}_p"] = p_base * scale
        profiles[f"load_{idx}_q"] = q_base * scale

    return profiles


def setup_const_controls(net, profiles, data_source):
    """Bind load profiles to network via ConstControl."""
    controls = []
    for idx in net.load.index:
        c_p = ConstControl(
            net, element="load", variable="p_mw",
            element_index=idx, data_source=data_source,
            profile_name=f"load_{idx}_p"
        )
        c_q = ConstControl(
            net, element="load", variable="q_mvar",
            element_index=idx, data_source=data_source,
            profile_name=f"load_{idx}_q"
        )
        controls.extend([c_p, c_q])
    return controls


# --- Graph extraction ---

def extract_edge_index_and_features(net):
    """
    Extract edge_index and static edge features from pandapower network.
    Combines lines and transformers into a single edge list.
    Returns:
        edge_index: np.ndarray [2, num_edges]
        edge_attr: np.ndarray [num_edges, n_edge_features]
        bus_order: list of bus indices (for aligning node features)
    """
    edge_from = []
    edge_to = []
    edge_r = []
    edge_x = []
    edge_max_i = []
    edge_length = []

    # Base impedance for per-unit (use 100 MVA, use first bus vn_kv as ref if needed)
    vn_ref = net.bus.vn_kv.values
    base_mva = 100.0

    def base_z(bus_idx):
        vn = net.bus.loc[bus_idx, "vn_kv"]
        return vn ** 2 / base_mva

    # Lines
    for _, row in net.line[net.line.in_service].iterrows():
        f, t = int(row.from_bus), int(row.to_bus)
        length = row.length_km / (row.parallel if "parallel" in row else 1)
        r = row.r_ohm_per_km * length
        x = row.x_ohm_per_km * length
        z_base = base_z(f)
        edge_from.append(f)
        edge_to.append(t)
        edge_r.append(r / z_base)
        edge_x.append(x / z_base)
        edge_max_i.append(row.max_i_ka)
        edge_length.append(length)

    # Transformers (equivalent pi-model impedance)
    if len(net.trafo) > 0:
        for _, row in net.trafo[net.trafo.in_service].iterrows():
            f, t = int(row.hv_bus), int(row.lv_bus)
            vk = row.vk_percent / 100.0
            vkr = row.vkr_percent / 100.0
            sn = row.sn_mva
            z_base = row.vn_hv_kv ** 2 / base_mva
            r_pu = vkr * (row.vn_hv_kv ** 2 / sn) / z_base
            x_pu = np.sqrt(vk ** 2 - vkr ** 2) * (row.vn_hv_kv ** 2 / sn) / z_base
            edge_from.append(f)
            edge_to.append(t)
            edge_r.append(r_pu)
            edge_x.append(x_pu)
            edge_max_i.append(sn / (row.vn_lv_kv * np.sqrt(3)))
            edge_length.append(0.0)

    edge_index = np.array([edge_from, edge_to], dtype=np.int64)
    edge_attr = np.column_stack([
        np.array(edge_r, dtype=np.float32),
        np.array(edge_x, dtype=np.float32),
        np.array(edge_max_i, dtype=np.float32),
        np.array(edge_length, dtype=np.float32),
    ])

    bus_order = sorted(set(edge_from + edge_to))
    bus_to_idx = {b: i for i, b in enumerate(bus_order)}

    # Remap edge_index to continuous 0..n_buses-1
    edge_index_cont = np.array([
        [bus_to_idx[f], bus_to_idx[t]] for f, t in zip(edge_from, edge_to)
    ]).T

    return edge_index_cont, edge_attr, bus_order, bus_to_idx


# --- Node features and labels ---

def build_node_features(net, ow, time_idx, bus_order, bus_to_idx):
    """
    Build node feature matrix [n_buses, n_features] for one time step.
    Features: P_injection, Q_injection, vn_kv (normalized), bus_type (slack, pq one-hot).
    Uses OutputWriter logged load values for the given time step.
    """
    n_buses = len(bus_order)
    slack_buses = set(net.ext_grid.bus.values)
    if len(net.gen) > 0 and "slack" in net.gen.columns:
        slack_buses |= set(net.gen[net.gen.slack].bus.values)

    p_inj = {b: 0.0 for b in bus_order}
    q_inj = {b: 0.0 for b in bus_order}

    # Loads (time-varying, from OutputWriter)
    load_p = ow.output["load.p_mw"].iloc[time_idx]
    load_q = ow.output["load.q_mvar"].iloc[time_idx]
    for idx in net.load[net.load.in_service].index:
        b = net.load.loc[idx, "bus"]
        if b in p_inj and idx in load_p.index:
            p_inj[b] -= load_p[idx]
        if b in q_inj and idx in load_q.index:
            q_inj[b] -= load_q[idx]

    # Gen: use res_gen (P, Q from power flow result) for consistency with labels
    if len(net.gen) > 0 and "res_gen.p_mw" in ow.output:
        gen_p = ow.output["res_gen.p_mw"].iloc[time_idx]
        gen_q = ow.output["res_gen.q_mvar"].iloc[time_idx]
        for idx in net.gen[net.gen.in_service].index:
            b = net.gen.loc[idx, "bus"]
            if b in p_inj and idx in gen_p.index:
                p_inj[b] += gen_p[idx]
            if b in q_inj and idx in gen_q.index:
                q_inj[b] += gen_q[idx]
    else:
        for _, row in net.gen[net.gen.in_service].iterrows():
            b = row.bus
            if b in p_inj:
                p_inj[b] += row.p_mw
            # no res_gen: Q stays 0 (fallback)
    # Sgen (has p_mw, q_mvar)
    for _, row in net.sgen[net.sgen.in_service].iterrows():
        b = row.bus
        if b in p_inj:
            p_inj[b] += row.p_mw
            q_inj[b] += row["q_mvar"] if "q_mvar" in row.index else 0

    vn_max = net.bus.vn_kv.max()
    X = np.zeros((n_buses, 5), dtype=np.float32)  # P, Q, vn_norm, type_slack, type_pq

    for i, b in enumerate(bus_order):
        X[i, 0] = p_inj.get(b, 0.0)
        X[i, 1] = q_inj.get(b, 0.0)
        X[i, 2] = net.bus.loc[b, "vn_kv"] / max(vn_max, 1e-6)
        if b in slack_buses:
            X[i, 3] = 1.0
            X[i, 4] = 0.0
        else:
            X[i, 3] = 0.0
            X[i, 4] = 1.0

    return X


def build_labels(net, ow, time_idx, bus_order, edge_index):
    """
    Build label dict: vm_pu, va_degree (nodes), p_from_mw, q_from_mvar, loading_percent (edges).
    Edge order matches extract_edge_index: lines first, then trafos.
    """
    n_buses = len(bus_order)
    n_edges = edge_index.shape[1]

    vm = ow.output["res_bus.vm_pu"].iloc[time_idx]
    va = ow.output["res_bus.va_degree"].iloc[time_idx]
    labels = {
        "vm_pu": np.array([vm.loc[b] if b in vm.index else np.nan for b in bus_order], dtype=np.float32),
        "va_degree": np.array([va.loc[b] if b in va.index else np.nan for b in bus_order], dtype=np.float32),
    }

    p_from = np.full(n_edges, np.nan, dtype=np.float32)
    q_from = np.full(n_edges, np.nan, dtype=np.float32)
    loading = np.full(n_edges, np.nan, dtype=np.float32)

    edge_idx = 0
    for _, row in net.line[net.line.in_service].iterrows():
        pf = ow.output["res_line.p_from_mw"].iloc[time_idx]
        qf = ow.output["res_line.q_from_mvar"].iloc[time_idx]
        ld = ow.output["res_line.loading_percent"].iloc[time_idx]
        if row.name in pf.index:
            p_from[edge_idx] = pf[row.name]
            q_from[edge_idx] = qf[row.name]
            loading[edge_idx] = ld[row.name]
        edge_idx += 1

    if len(net.trafo) > 0 and "res_trafo.p_hv_mw" in ow.output:
        for _, row in net.trafo[net.trafo.in_service].iterrows():
            pf = ow.output["res_trafo.p_hv_mw"].iloc[time_idx]
            qf = ow.output["res_trafo.q_hv_mvar"].iloc[time_idx]
            ld = ow.output["res_trafo.loading_percent"].iloc[time_idx]
            if row.name in pf.index:
                p_from[edge_idx] = pf[row.name]
                q_from[edge_idx] = qf[row.name]
                loading[edge_idx] = ld[row.name]
            edge_idx += 1

    labels["p_from_mw"] = p_from
    labels["q_from_mvar"] = q_from
    labels["loading_percent"] = loading
    return labels


# --- Main pipeline ---

def run_timeseries_simulation(net, time_steps, profiles):
    """Run pandapower timeseries and return OutputWriter."""
    ds = DFData(profiles)
    setup_const_controls(net, profiles, ds)

    ow = OutputWriter(net, time_steps=time_steps, output_path=None)
    ow.log_variable("res_bus", "vm_pu")
    ow.log_variable("res_bus", "va_degree")
    ow.log_variable("res_bus", "p_mw")
    ow.log_variable("res_bus", "q_mvar")
    ow.log_variable("load", "p_mw")
    ow.log_variable("load", "q_mvar")
    if len(net.gen) > 0:
        ow.log_variable("res_gen", "p_mw")
        ow.log_variable("res_gen", "q_mvar")
    ow.log_variable("res_line", "p_from_mw")
    ow.log_variable("res_line", "q_from_mvar")
    ow.log_variable("res_line", "loading_percent")
    if len(net.trafo) > 0:
        ow.log_variable("res_trafo", "p_hv_mw")
        ow.log_variable("res_trafo", "q_hv_mvar")
        ow.log_variable("res_trafo", "loading_percent")

    run_timeseries(net, time_steps, verbose=True)
    return ow


def generate_dataset(
    net,
    n_timesteps=100,
    output_dir=None,
    seed=42,
    net_name=None,
):
    """
    Generate GNN power flow dataset.

    Args:
        net: pandapower network
        n_timesteps: number of time steps (default 100 for quick test; use 8760 for full year)
        output_dir: directory to save data (default: data/<net_name>_timeseries)
        seed: random seed for load profiles
        net_name: override name for output folder (default: from net or 'unnamed')

    Returns:
        Path to output directory
    """
    if net_name is None:
        try:
            net_name = net["name"] if "name" in net and net["name"] else "unnamed"
        except (KeyError, TypeError):
            net_name = "unnamed"
    if output_dir is None:
        output_dir = Path(_SCRIPT_DIR.parent) / "data" / f"{net_name}_timeseries"
    output_dir = Path(output_dir)
    samples_dir = output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Creating load profiles for %d timesteps", n_timesteps)
    profiles = create_load_profiles(net, n_timesteps=n_timesteps, seed=seed)
    time_steps = range(n_timesteps)

    logger.info("Running timeseries power flow...")
    ow = run_timeseries_simulation(net, list(time_steps), profiles)

    # Check convergence
    failed = ow.output["Parameters"]["powerflow_failed"]
    n_failed = failed.sum()
    if n_failed > 0:
        logger.warning("%d / %d time steps failed to converge", n_failed, n_timesteps)

    logger.info("Extracting graph structure...")
    edge_index, edge_attr, bus_order, bus_to_idx = extract_edge_index_and_features(net)

    graph_info = {
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "bus_order": bus_order,
        "bus_to_idx": bus_to_idx,
        "n_buses": len(bus_order),
        "n_edges": edge_index.shape[1],
    }
    with open(output_dir / "graph_info.pkl", "wb") as f:
        pickle.dump(graph_info, f)

    logger.info("Building samples...")
    valid_count = 0
    for t in tqdm(range(n_timesteps), desc="Saving samples", unit="sample"):
        if failed.iloc[t]:
            continue
        try:
            x = build_node_features(net, ow, t, bus_order, bus_to_idx)
            y = build_labels(net, ow, t, bus_order, edge_index)
            np.savez_compressed(
                samples_dir / f"{t:05d}.npz",
                x=x,
                vm_pu=y["vm_pu"],
                va_degree=y["va_degree"],
                p_from_mw=y["p_from_mw"],
                q_from_mvar=y["q_from_mvar"],
                loading_percent=y["loading_percent"],
                time_step=t,
            )
            valid_count += 1
        except Exception as e:
            logger.warning("Skip timestep %d: %s", t, e)

    logger.info("Saved %d valid samples to %s", valid_count, output_dir)
    return output_dir


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate GNN power flow dataset")
    parser.add_argument("--net", default="case14", choices=["case14", "case33bw", "case30"],
                        help="Test network name")
    parser.add_argument("--n_timesteps", type=int, default=100,
                        help="Number of time steps (default 100)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    net_map = {
        "case14": pp.networks.case14,
        "case33bw": pp.networks.case33bw,
        "case30": pp.networks.case30,
    }
    net = net_map[args.net]()
    generate_dataset(
        net,
        n_timesteps=args.n_timesteps,
        output_dir=args.output_dir,
        seed=args.seed,
        net_name=args.net,
    )


if __name__ == "__main__":
    main()
