#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate power flow dataset for PINN (with Ybus + baseMVA).
Includes Ybus (G, B) and base_mva in graph_info for physics constraints.

Usage:
    python -m gnn_pinn.data_generation_pinn.generate_pf_dataset_pinn --net case14 --n_timesteps 100 --output_dir gnn_pinn/data/case14_pinn
    # For IEEE123 (or any custom pandapower net), export your net to a pickle first:
    #   python -c "import pickle; pickle.dump(net, open('ieee123_net.pkl','wb'))"
    # then:
    python -m gnn_pinn.data_generation_pinn.generate_pf_dataset_pinn --net ieee123 --net_pickle ieee123_net.pkl --n_timesteps 200 --output_dir gnn_pinn/data/ieee123_pinn

Output:
    <output_dir>/graph_info.pkl  - edge_index, edge_attr, Ybus_G, Ybus_B, base_mva, ...
    <output_dir>/samples/00000.npz, ... - x, vm_pu, va_degree, ...
"""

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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_BUILTIN_NETS = {
    "case14":   "case14",
    "case30":   "case30",
    "case39":   "case39",
    "case57":   "case57",
    "case118":  "case118",
    "case300":  "case300",
    "case33bw": "case33bw",
    "case9":    "case9",
}


def load_pandapower_net(net_name: str, net_pickle: str | None = None):
    """
    Load a pandapower network.

    Built-in: case9, case14, case30, case39, case57, case118, case300, case33bw.
    Custom:   pass --net_pickle pointing to a pickled pandapower net.
    """
    net_name = (net_name or "").strip()
    if net_name in _BUILTIN_NETS:
        return getattr(pp.networks, _BUILTIN_NETS[net_name])()

    if net_pickle is None:
        raise ValueError(
            f"--net {net_name!r} is not a built-in network. "
            f"Built-ins: {list(_BUILTIN_NETS)}. "
            f"For custom nets pass --net_pickle pointing to a pickled pandapower net."
        )
    net_pkl = Path(net_pickle)
    if not net_pkl.exists():
        raise FileNotFoundError(f"net pickle not found: {net_pkl}")
    with open(net_pkl, "rb") as f:
        net = pickle.load(f)
    return net


def create_load_profiles(net, n_timesteps=8760, seed=42,
                         scale_min=0.3, scale_max=1.3):
    """Create synthetic load profiles for all loads."""
    np.random.seed(seed)
    profiles = pd.DataFrame()
    mid = (scale_min + scale_max) / 2
    amp = (scale_max - scale_min) / 2
    noise_std = amp * 0.25
    for idx in net.load.index:
        bus = net.load.loc[idx, "bus"]
        p_base = net.load.loc[idx, "p_mw"]
        q_base = net.load.loc[idx, "q_mvar"]
        hours = np.arange(n_timesteps) % 24
        daily = mid + amp * np.sin(2 * np.pi * hours / 24)
        noise = noise_std * np.random.randn(n_timesteps)
        scale = np.clip(daily + noise, scale_min, scale_max)
        profiles[f"load_{idx}_p"] = p_base * scale
        profiles[f"load_{idx}_q"] = q_base * scale
    return profiles


def setup_const_controls(net, profiles, data_source):
    """Bind load profiles to network."""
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


def extract_edge_index_and_features(net):
    """Extract edge_index, edge_attr, bus_order from pandapower network."""
    edge_from = []
    edge_to = []
    edge_r = []
    edge_x = []
    edge_max_i = []
    edge_length = []

    base_mva = 100.0

    def base_z(bus_idx):
        vn = net.bus.loc[bus_idx, "vn_kv"]
        return vn ** 2 / base_mva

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
    n_edges = len(edge_from)
    edge_attr = np.column_stack([
        np.array(edge_r,      dtype=np.float32),
        np.array(edge_x,      dtype=np.float32),
        np.array(edge_max_i,  dtype=np.float32),
        np.array(edge_length, dtype=np.float32),
        np.ones(n_edges,      dtype=np.float32),  # in_service=1 for all active edges
    ])

    bus_order = sorted(set(edge_from + edge_to))
    bus_to_idx = {b: i for i, b in enumerate(bus_order)}
    edge_index_cont = np.array([
        [bus_to_idx[f], bus_to_idx[t]] for f, t in zip(edge_from, edge_to)
    ]).T

    return edge_index_cont, edge_attr, bus_order, bus_to_idx


def build_node_features(net, ow, time_idx, bus_order, bus_to_idx):
    """Build node feature matrix for one time step."""
    n_buses = len(bus_order)
    slack_buses = set(net.ext_grid.bus.values)
    if len(net.gen) > 0 and "slack" in net.gen.columns:
        slack_buses |= set(net.gen[net.gen.slack].bus.values)

    p_inj = {b: 0.0 for b in bus_order}
    q_inj = {b: 0.0 for b in bus_order}

    load_p = ow.output["load.p_mw"].iloc[time_idx]
    load_q = ow.output["load.q_mvar"].iloc[time_idx]
    for idx in net.load[net.load.in_service].index:
        b = net.load.loc[idx, "bus"]
        if b in p_inj and idx in load_p.index:
            p_inj[b] -= load_p[idx]
        if b in q_inj and idx in load_q.index:
            q_inj[b] -= load_q[idx]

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

    for _, row in net.sgen[net.sgen.in_service].iterrows():
        b = row.bus
        if b in p_inj:
            p_inj[b] += row.p_mw
            q_inj[b] += row["q_mvar"] if "q_mvar" in row.index else 0

    vn_max = net.bus.vn_kv.max()
    X = np.zeros((n_buses, 5), dtype=np.float32)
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
    """Build label dict: vm_pu, va_degree, p_from_mw, q_from_mvar, loading_percent."""
    n_buses = len(bus_order)
    n_edges = edge_index.shape[1]

    vm = ow.output["res_bus.vm_pu"].iloc[time_idx]
    va = ow.output["res_bus.va_degree"].iloc[time_idx]
    labels = {
        "vm_pu": np.array([vm.loc[b] if b in vm.index else np.nan for b in bus_order], dtype=np.float32),
        "va_degree": np.array([va.loc[b] if b in va.index else np.nan for b in bus_order], dtype=np.float32),
    }

    p_from = np.full(n_edges, np.nan, dtype=np.float32)
    p_to   = np.full(n_edges, np.nan, dtype=np.float32)
    q_from = np.full(n_edges, np.nan, dtype=np.float32)
    loading = np.full(n_edges, np.nan, dtype=np.float32)
    edge_idx = 0
    for _, row in net.line[net.line.in_service].iterrows():
        pf = ow.output["res_line.p_from_mw"].iloc[time_idx]
        pt = ow.output.get("res_line.p_to_mw", {})
        qf = ow.output["res_line.q_from_mvar"].iloc[time_idx]
        ld = ow.output["res_line.loading_percent"].iloc[time_idx]
        if row.name in pf.index:
            p_from[edge_idx]  = pf[row.name]
            if hasattr(pt, 'iloc'): p_to[edge_idx] = pt.iloc[time_idx][row.name] if row.name in pt.iloc[time_idx].index else np.nan
            q_from[edge_idx]  = qf[row.name]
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
    labels["p_to_mw"]   = p_to
    labels["q_from_mvar"] = q_from
    labels["loading_percent"] = loading
    return labels


def _apply_profile_step(net, profiles, t):
    """Set net load/gen values from profiles at timestep t."""
    for idx in net.load.index:
        col_p = f"load_{idx}_p"
        col_q = f"load_{idx}_q"
        if col_p in profiles.columns:
            net.load.at[idx, "p_mw"] = float(profiles[col_p].iloc[t])
        if col_q in profiles.columns:
            net.load.at[idx, "q_mvar"] = float(profiles[col_q].iloc[t])


def _build_sample_from_net(net, bus_order, edge_index, bus_to_idx):
    """Build (x, labels) directly from current net results (after runpp)."""
    n_buses = len(bus_order)
    slack_buses = set(net.ext_grid.bus.values)
    if len(net.gen) > 0 and "slack" in net.gen.columns:
        slack_buses |= set(net.gen[net.gen.slack].bus.values)

    p_inj = {b: 0.0 for b in bus_order}
    q_inj = {b: 0.0 for b in bus_order}
    for idx in net.load[net.load.in_service].index:
        b = net.load.loc[idx, "bus"]
        if b in p_inj:
            p_inj[b] -= net.load.at[idx, "p_mw"]
            q_inj[b] -= net.load.at[idx, "q_mvar"]
    for _, row in net.gen[net.gen.in_service].iterrows():
        b = row.bus
        if b in p_inj:
            p_inj[b] += net.res_gen.at[row.name, "p_mw"] if "p_mw" in net.res_gen.columns else row.p_mw
            q_inj[b] += net.res_gen.at[row.name, "q_mvar"] if "q_mvar" in net.res_gen.columns else 0
    for _, row in net.sgen[net.sgen.in_service].iterrows():
        b = row.bus
        if b in p_inj:
            p_inj[b] += row.p_mw
            q_inj[b] += row.get("q_mvar", 0)

    vn_max = net.bus.vn_kv.max()
    X = np.zeros((n_buses, 5), dtype=np.float32)
    for i, b in enumerate(bus_order):
        X[i, 0] = p_inj.get(b, 0.0)
        X[i, 1] = q_inj.get(b, 0.0)
        X[i, 2] = net.bus.loc[b, "vn_kv"] / max(vn_max, 1e-6)
        if b in slack_buses:
            X[i, 3] = 1.0
        else:
            X[i, 4] = 1.0

    vm = net.res_bus["vm_pu"]
    va = net.res_bus["va_degree"]
    n_edges = edge_index.shape[1]
    ei_from = edge_index[0]; ei_to = edge_index[1]

    y = {
        "vm_pu":    np.array([vm.get(b, np.nan) for b in bus_order], dtype=np.float32),
        "va_degree": np.array([va.get(b, np.nan) for b in bus_order], dtype=np.float32),
    }
    p_from = np.full(n_edges, np.nan, dtype=np.float32)
    p_to   = np.full(n_edges, np.nan, dtype=np.float32)  # for G identification
    q_from = np.full(n_edges, np.nan, dtype=np.float32)
    loading = np.full(n_edges, np.nan, dtype=np.float32)
    line_rows = list(net.line[net.line.in_service].index)
    for k, ln in enumerate(line_rows):
        if k < n_edges:
            p_from[k]  = net.res_line.at[ln, "p_from_mw"]     if ln in net.res_line.index else np.nan
            p_to[k]    = net.res_line.at[ln, "p_to_mw"]       if ln in net.res_line.index else np.nan
            q_from[k]  = net.res_line.at[ln, "q_from_mvar"]   if ln in net.res_line.index else np.nan
            loading[k] = net.res_line.at[ln, "loading_percent"] if ln in net.res_line.index else np.nan
    y["p_from_mw"] = p_from; y["p_to_mw"] = p_to
    y["q_from_mvar"] = q_from; y["loading_percent"] = loading
    return X, y


def extract_ybus_aligned(net, bus_order):
    """Extract Ybus (G, B) aligned to bus_order. Requires runpp or timeseries to have run."""
    bus_ord = np.array([net._pd2ppc_lookups["bus"][b] for b in bus_order])
    Ybus_ppc = net._ppc["internal"]["Ybus"].toarray()
    Ybus_aligned = Ybus_ppc[np.ix_(bus_ord, bus_ord)]
    G = np.float32(Ybus_aligned.real)
    B = np.float32(Ybus_aligned.imag)
    base_mva = float(net._ppc["baseMVA"])
    return G, B, base_mva


def generate_dataset(net, n_timesteps=100, output_dir=None, seed=42, net_name="case14",
                     scale_min=0.3, scale_max=1.3):
    """Generate PINN dataset with Ybus for a pandapower net."""
    if output_dir is None:
        output_dir = Path(_SCRIPT_DIR.parent) / "data" / f"{net_name}_pinn"
    output_dir = Path(output_dir)
    samples_dir = output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Creating load profiles for %d timesteps (scale=[%.2f, %.2f])",
                n_timesteps, scale_min, scale_max)
    profiles = create_load_profiles(net, n_timesteps=n_timesteps, seed=seed,
                                    scale_min=scale_min, scale_max=scale_max)

    logger.info("Extracting graph structure...")
    edge_index, edge_attr, bus_order, bus_to_idx = extract_edge_index_and_features(net)

    logger.info("Extracting Ybus (base case)...")
    runpp(net, enforce_q_lims=False)
    Ybus_G, Ybus_B, base_mva = extract_ybus_aligned(net, bus_order)

    graph_info = {
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "bus_order": bus_order,
        "bus_to_idx": bus_to_idx,
        "n_buses": len(bus_order),
        "n_edges": edge_index.shape[1],
        "Ybus_G": Ybus_G,
        "Ybus_B": Ybus_B,
        "base_mva": base_mva,
    }
    with open(output_dir / "graph_info.pkl", "wb") as f:
        pickle.dump(graph_info, f)

    logger.info("Running power flow for %d timesteps (manual loop)...", n_timesteps)
    valid_count = 0
    n_failed = 0
    for t in tqdm(range(n_timesteps), desc="Timesteps", unit="step"):
        try:
            _apply_profile_step(net, profiles, t)
            runpp(net, enforce_q_lims=False)
            x, y = _build_sample_from_net(net, bus_order, edge_index, bus_to_idx)
            np.savez_compressed(
                samples_dir / f"{t:05d}.npz",
                x=x,
                vm_pu=y["vm_pu"],
                va_degree=y["va_degree"],
                p_from_mw=y["p_from_mw"],
                p_to_mw=y["p_to_mw"],
                q_from_mvar=y["q_from_mvar"],
                loading_percent=y["loading_percent"],
                time_step=t,
            )
            valid_count += 1
        except Exception as e:
            n_failed += 1
            logger.debug("Skip timestep %d: %s", t, e)
    if n_failed > 0:
        logger.warning("%d / %d time steps failed to converge", n_failed, n_timesteps)

    logger.info("Saved %d valid samples to %s", valid_count, output_dir)
    return output_dir


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate PINN dataset (with Ybus/baseMVA)")
    parser.add_argument("--net", default="case14",
                        help="Network name. 'case14' is built-in; others require --net_pickle (e.g. 'ieee123').")
    parser.add_argument("--net_pickle", type=str, default=None,
                        help="Pickle file containing a pandapower net (required for --net ieee123/custom).")
    parser.add_argument("--n_timesteps", type=int, default=100)
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Default: gnn_pinn/data/<net>_pinn")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale_min", type=float, default=0.3,
                        help="Min load scale factor (default 0.3). Use ~0.85 for large/stressed nets.")
    parser.add_argument("--scale_max", type=float, default=1.3,
                        help="Max load scale factor (default 1.3). Use ~1.15 for large/stressed nets.")
    args = parser.parse_args()

    net = load_pandapower_net(args.net, net_pickle=args.net_pickle)
    generate_dataset(
        net,
        n_timesteps=args.n_timesteps,
        output_dir=args.output_dir,
        seed=args.seed,
        net_name=args.net,
        scale_min=args.scale_min,
        scale_max=args.scale_max,
    )


if __name__ == "__main__":
    main()
