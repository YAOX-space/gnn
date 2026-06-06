# -*- coding: utf-8 -*-
"""
PyTorch Geometric dataset for PINN power flow (with optional Ybus).
"""

import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data


class PFDatasetPinn(Dataset):
    """
    Dataset for PINN: loads graph_info + samples.
    Ybus_G, Ybus_B optional when ybus_mode=unknown.
    mask_G, mask_B optional for ybus_mode=partial.
    """

    def __init__(self, data_dir, indices=None, normalize=True, scaler=None,
                 ybus_mode="known", train_noise=0.0):
        data_dir = Path(data_dir)
        with open(data_dir / "graph_info.pkl", "rb") as f:
            self.graph_info = pickle.load(f)

        self.ybus_mode = ybus_mode
        required = ["edge_index", "edge_attr", "base_mva", "n_buses"]
        for k in required:
            if k not in self.graph_info:
                raise KeyError(f"graph_info must contain {k}")

        if ybus_mode in ("known", "partial"):
            if "Ybus_G" not in self.graph_info or "Ybus_B" not in self.graph_info:
                raise KeyError(
                    f"ybus_mode={ybus_mode} requires Ybus_G, Ybus_B in graph_info"
                )
            self.Ybus_G = torch.from_numpy(self.graph_info["Ybus_G"]).float()
            self.Ybus_B = torch.from_numpy(self.graph_info["Ybus_B"]).float()
        else:
            self.Ybus_G = None
            self.Ybus_B = None

        if ybus_mode == "partial":
            if "mask_G" not in self.graph_info or "mask_B" not in self.graph_info:
                raise KeyError("ybus_mode=partial requires mask_G, mask_B in graph_info")
            self.mask_G = self.graph_info["mask_G"]
            self.mask_B = self.graph_info["mask_B"]
        else:
            self.mask_G = None
            self.mask_B = None

        samples_dir = data_dir / "samples"
        self.sample_paths = sorted(samples_dir.glob("*.npz"))
        if not self.sample_paths:
            raise FileNotFoundError(f"No samples in {samples_dir}")

        ei = torch.from_numpy(self.graph_info["edge_index"]).long()
        ea = torch.from_numpy(self.graph_info["edge_attr"]).float()
        self.n_orig_edges = ei.shape[1]  # before doubling, for branch-flow head
        # Undirected network: add reverse edges so GATConv receives messages from both sides.
        self.edge_index = torch.cat([ei, ei.flip(0)], dim=1)
        self.edge_attr = torch.cat([ea, ea], dim=0)
        self.base_mva = float(self.graph_info["base_mva"])

        if indices is not None:
            self.sample_paths = [self.sample_paths[i] for i in indices]

        self.normalize = normalize
        self.scaler = scaler
        self.train_noise = train_noise  # Gaussian σ as fraction of P/Q std (0 = off)
        self._has_branch = False  # set True after scaler is ready
        if scaler is None and normalize:
            self._compute_scaler()
        if self.scaler and "pf_mean" in self.scaler:
            self._has_branch = True

    def _compute_scaler(self):
        """Compute mean/std from all samples, and the slack bus reference angle."""
        x_all, vm_all, va_all = [], [], []
        for p in self.sample_paths:
            d = np.load(p)
            x_all.append(d["x"])
            vm_all.append(d["vm_pu"])
            va_all.append(d["va_degree"])
        x_all = np.array(x_all)
        vm_all = np.array(vm_all)
        va_deg = np.array(va_all)
        va_all = va_deg * (np.pi / 180.0)

        # pandapower always sets slack bus angle to exactly 0 rad.
        va_ref_rad = 0.0

        x_pq = x_all[:, :, :2].reshape(-1, 2)
        va_std_raw = float(np.nanstd(va_all) + 1e-8)
        va_std_safe = max(va_std_raw, 0.02)

        # Branch flow statistics for multi-task normalization
        pf_all, qf_all = [], []
        for p in self.sample_paths:
            d = np.load(p)
            if "p_from_mw" in d:
                pf_all.append(d["p_from_mw"])
                qf_all.append(d["q_from_mvar"])
        has_branch = len(pf_all) > 0 and not np.all(np.isnan(np.concatenate(pf_all)))
        if has_branch:
            pf_flat = np.concatenate(pf_all)
            qf_flat = np.concatenate(qf_all)
            pf_mean = float(np.nanmean(pf_flat))
            pf_std  = float(np.nanstd(pf_flat) + 1e-8)
            qf_mean = float(np.nanmean(qf_flat))
            qf_std  = float(np.nanstd(qf_flat) + 1e-8)
        else:
            pf_mean = pf_std = qf_mean = qf_std = 0.0

        self.scaler = {
            "x_p_mean": float(np.nanmean(x_pq[:, 0])),
            "x_p_std": float(np.nanstd(x_pq[:, 0]) + 1e-8),
            "x_q_mean": float(np.nanmean(x_pq[:, 1])),
            "x_q_std": float(np.nanstd(x_pq[:, 1]) + 1e-8),
            "vm_mean": float(np.nanmean(vm_all)),
            "vm_std": float(np.nanstd(vm_all) + 1e-8),
            "va_mean": float(np.nanmean(va_all)),
            "va_std": va_std_safe,
            "va_ref_rad": va_ref_rad,
            "pf_mean": pf_mean, "pf_std": pf_std,
            "qf_mean": qf_mean, "qf_std": qf_std,
            "has_branch": has_branch,
        }
        self._has_branch = has_branch

    def __len__(self):
        return len(self.sample_paths)

    def __getitem__(self, idx):
        d = np.load(self.sample_paths[idx])
        x = torch.from_numpy(d["x"]).float()
        p_mw = torch.from_numpy(d["x"][:, 0].copy()).float()
        q_mvar = torch.from_numpy(d["x"][:, 1].copy()).float()

        y_vm = torch.from_numpy(d["vm_pu"]).float()
        y_va = torch.from_numpy(d["va_degree"]).float() * (np.pi / 180.0)

        if self.normalize and self.scaler is not None:
            x = x.clone()
            x[:, 0] = (x[:, 0] - self.scaler["x_p_mean"]) / self.scaler["x_p_std"]
            x[:, 1] = (x[:, 1] - self.scaler["x_q_mean"]) / self.scaler["x_q_std"]
            y_vm = (y_vm - self.scaler["vm_mean"]) / self.scaler["vm_std"]
            y_va = (y_va - self.scaler["va_mean"]) / self.scaler["va_std"]

        # Measurement noise augmentation: simulate PMU errors during training.
        # Applied AFTER normalization so σ is in normalized units (σ=0.01 ≈ 1% of range).
        if self.train_noise > 0:
            x = x.clone()
            x[:, 0] = x[:, 0] + self.train_noise * torch.randn_like(x[:, 0])  # P noise
            x[:, 1] = x[:, 1] + self.train_noise * torch.randn_like(x[:, 1])  # Q noise

        slack_mask = x[:, 3] > 0.5
        if self.normalize and self.scaler:
            va_ref_rad = self.scaler.get("va_ref_rad", 0.0)
            va_ref_norm = (va_ref_rad - self.scaler["va_mean"]) / self.scaler["va_std"]
        else:
            va_ref_norm = self.scaler.get("va_ref_rad", 0.0) if self.scaler else 0.0

        # Per-sample topology for N-1 contingency data
        # (N-1 samples embed their own edge_index/Ybus; base samples use dataset-level values)
        if "edge_index" in d:
            ei_s = torch.from_numpy(d["edge_index"].astype(np.int64))
            ea_s = torch.from_numpy(d["edge_attr"].astype(np.float32))
            ei_bi = torch.cat([ei_s, ei_s.flip(0)], dim=1)
            ea_bi = torch.cat([ea_s, ea_s], dim=0)
            n_orig_s = ei_s.shape[1]
            # Per-sample Ybus tensors (needed for physics loss)
            Ybus_G_s = torch.from_numpy(d["Ybus_G"].astype(np.float32))
            Ybus_B_s = torch.from_numpy(d["Ybus_B"].astype(np.float32))
        else:
            ei_bi, ea_bi, n_orig_s = self.edge_index, self.edge_attr, self.n_orig_edges
            Ybus_G_s = self.Ybus_G if self.Ybus_G is not None else None
            Ybus_B_s = self.Ybus_B if self.Ybus_B is not None else None

        data = Data(
            x=x,
            edge_index=ei_bi,
            edge_attr=ea_bi,
            y_vm=y_vm,
            y_va=y_va,
            slack_mask=slack_mask,
            va_ref_norm=torch.tensor(va_ref_norm, dtype=torch.float32),
            p_mw=p_mw,
            q_mvar=q_mvar,
            n_orig_edges=n_orig_s,
        )
        if Ybus_G_s is not None:
            data.Ybus_G = Ybus_G_s
            data.Ybus_B = Ybus_B_s
        # PyG DataLoader drops non-tensor attrs; pass dataset.scaler directly to predict_exact()

        # Branch-to power for G identification: P_loss = p_from + p_to = G_ij * f(V,θ)
        # Always set (NaN when unavailable) so PyG batch is consistent across all samples.
        n_edges_raw = len(d["p_from_mw"])
        if "p_to_mw" in d:
            pt = d["p_to_mw"].copy().astype(np.float32)
        else:
            pt = np.full(n_edges_raw, float('nan'), dtype=np.float32)
        data.p_to_mw = torch.from_numpy(pt)
        data.p_from_mw_raw = torch.from_numpy(d["p_from_mw"].copy().astype(np.float32))

        # Branch flow labels for multi-task supervision
        if self._has_branch and self.scaler.get("has_branch"):
            pf = d["p_from_mw"].copy().astype(np.float32)
            qf = d["q_from_mvar"].copy().astype(np.float32)
            # Replace NaN with 0 (disconnected lines); model will ignore via mask
            nan_mask = np.isnan(pf) | np.isnan(qf)
            pf[nan_mask] = 0.0; qf[nan_mask] = 0.0
            if self.normalize and self.scaler:
                pf = (pf - self.scaler["pf_mean"]) / self.scaler["pf_std"]
                qf = (qf - self.scaler["qf_mean"]) / self.scaler["qf_std"]
            data.y_pf   = torch.from_numpy(pf)
            data.y_qf   = torch.from_numpy(qf)
            data.pf_mask = torch.from_numpy(~nan_mask)

        return data


def get_train_val_test_splits(dataset, train_ratio=0.7, val_ratio=0.15, seed=42):
    """Split dataset indices for train/val/test."""
    n = len(dataset)
    perm = np.random.RandomState(seed).permutation(n)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_idx = perm[:n_train].tolist()
    val_idx = perm[n_train : n_train + n_val].tolist()
    test_idx = perm[n_train + n_val :].tolist()
    return train_idx, val_idx, test_idx
