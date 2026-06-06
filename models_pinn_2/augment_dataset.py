#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data augmentation via Gaussian perturbation of bus P/Q injections.

For each converged sample, perturbs each load element by Gaussian noise
and re-solves with runpp. Power flow is Lipschitz-smooth in injections,
so small ε-perturbations yield valid nearby (Vm,Va) training points.

Usage:
    python -m models_pinn_2.augment_dataset \
        --data_dir data/case300_pinn_v2 \
        --net case300 \
        --n_aug 3 --noise_frac 0.02 \
        --output_dir data/case300_pinn_v2_aug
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


def _build_sample(net, bus_order, edge_index, bus_to_idx):
    sys.path.insert(0, str(_REPO))
    from data_generation_pinn.generate_pf_dataset_pinn import _build_sample_from_net
    return _build_sample_from_net(net, bus_order, edge_index, bus_to_idx)


def augment(data_dir, net_name, n_aug=3, noise_frac=0.02, output_dir=None, seed=0):
    data_dir = Path(data_dir)
    if output_dir is None:
        output_dir = data_dir.parent / (data_dir.name + "_aug")
    output_dir = Path(output_dir)
    out_samples = output_dir / "samples"
    out_samples.mkdir(parents=True, exist_ok=True)

    shutil.copy(data_dir / "graph_info.pkl", output_dir / "graph_info.pkl")
    with open(data_dir / "graph_info.pkl", "rb") as f:
        gi = pickle.load(f)
    bus_order = gi["bus_order"]
    bus_to_idx = gi["bus_to_idx"]
    edge_index = gi["edge_index"]

    # Load net and snapshot base loads for restoration
    net = _load_net(net_name)
    base_p = net.load["p_mw"].values.copy()
    base_q = net.load["q_mvar"].values.copy()
    load_ids = net.load.index.tolist()

    # Per-bus scheduled generation (fixed; only loads vary across samples)
    bus_order = gi["bus_order"]
    bus_sched_p = {b: 0.0 for b in bus_order}
    bus_sched_q = {b: 0.0 for b in bus_order}
    for _, row in net.gen[net.gen.in_service].iterrows():
        if row.bus in bus_sched_p:
            bus_sched_p[row.bus] += row.p_mw
    for _, row in net.sgen[net.sgen.in_service].iterrows():
        if row.bus in bus_sched_p:
            bus_sched_p[row.bus] += row.p_mw
            bus_sched_q[row.bus] += row.get("q_mvar", 0.0)

    # Base total load per bus (for proportional splitting)
    bus_base_total_p = {}
    bus_base_total_q = {}
    for k, lid in enumerate(load_ids):
        b = net.load.loc[lid, "bus"]
        bus_base_total_p[b] = bus_base_total_p.get(b, 0.0) + base_p[k]
        bus_base_total_q[b] = bus_base_total_q.get(b, 0.0) + base_q[k]

    rng = np.random.RandomState(seed)
    sample_paths = sorted((data_dir / "samples").glob("*.npz"))

    # Copy originals
    for sp in sample_paths:
        shutil.copy(sp, out_samples / sp.name)

    logger.info("Augmenting %d samples × %d (noise=%.1f%%)",
                len(sample_paths), n_aug, noise_frac * 100)

    aug_ok = 0
    aug_fail = 0
    t_idx = len(sample_paths)

    for sp in tqdm(sample_paths, desc="Augment"):
        # Recover this sample's operating point from its P/Q injection features.
        # x[:,0] = P_gen_sched - P_load at each bus; since only loads vary,
        # P_load[b] = P_gen_sched[b] - x[b, 0].
        s = np.load(sp)
        p_inj_s = s["x"][:, 0]
        q_inj_s = s["x"][:, 1]
        sample_p = np.empty(len(load_ids))
        sample_q = np.empty(len(load_ids))
        for k, lid in enumerate(load_ids):
            b = net.load.loc[lid, "bus"]
            if b in bus_to_idx:
                bidx = bus_to_idx[b]
                total_p = bus_base_total_p.get(b, 0.0)
                total_q = bus_base_total_q.get(b, 0.0)
                bus_load_p = max(bus_sched_p.get(b, 0.0) - float(p_inj_s[bidx]), 0.0)
                bus_load_q = max(bus_sched_q.get(b, 0.0) - float(q_inj_s[bidx]), 0.0)
                frac_p = base_p[k] / total_p if total_p > 1e-6 else 1.0
                frac_q = base_q[k] / total_q if total_q > 1e-6 else 1.0
                sample_p[k] = bus_load_p * frac_p
                sample_q[k] = bus_load_q * frac_q
            else:
                sample_p[k] = base_p[k]
                sample_q[k] = base_q[k]

        for _ in range(n_aug):
            # Perturb each load by independent Gaussian noise around this sample's point
            noise = 1.0 + rng.randn(len(load_ids)) * noise_frac
            noise = np.clip(noise, 0.5, 2.0)
            for k, lid in enumerate(load_ids):
                net.load.at[lid, "p_mw"]   = sample_p[k] * noise[k]
                net.load.at[lid, "q_mvar"] = sample_q[k] * noise[k]
            try:
                runpp(net, enforce_q_lims=False)
                x, y = _build_sample(net, bus_order, edge_index, bus_to_idx)
                np.savez_compressed(
                    out_samples / f"{t_idx:05d}.npz",
                    x=x,
                    vm_pu=y["vm_pu"], va_degree=y["va_degree"],
                    p_from_mw=y["p_from_mw"], q_from_mvar=y["q_from_mvar"],
                    loading_percent=y["loading_percent"], time_step=t_idx,
                )
                aug_ok += 1
                t_idx += 1
            except Exception:
                aug_fail += 1

    # Restore base loads
    for k, lid in enumerate(load_ids):
        net.load.at[lid, "p_mw"]   = base_p[k]
        net.load.at[lid, "q_mvar"] = base_q[k]

    total = len(sample_paths) + aug_ok
    logger.info("Done: %d orig + %d aug = %d total  (%d failed)",
                len(sample_paths), aug_ok, total, aug_fail)
    return output_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",    required=True)
    p.add_argument("--net",         required=True, help="e.g. case300")
    p.add_argument("--n_aug",       type=int,   default=3,    help="augmented per original")
    p.add_argument("--noise_frac",  type=float, default=0.02, help="Gaussian σ as fraction of load")
    p.add_argument("--output_dir",  default=None)
    p.add_argument("--seed",        type=int,   default=0)
    args = p.parse_args()
    augment(args.data_dir, args.net, args.n_aug, args.noise_frac,
            output_dir=args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
