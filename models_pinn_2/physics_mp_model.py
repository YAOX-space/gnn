# -*- coding: utf-8 -*-
"""
PhysicsGNN: Physics-aware message passing for power flow.

Architecture (K iterations):
  h_init = MLP_enc(x)                         # encode input features

  For k = 1..K:
    (Vr_i, Vi_i) = MLP_volt(h_i)              # decode voltage estimate from hidden state
    m_ij^P = G_ij*(Vr_i Vr_j + Vi_i Vi_j) + B_ij*(Vi_i Vr_j - Vr_i Vi_j)  # power physics
    m_ij^Q = G_ij*(Vi_i Vr_j - Vr_i Vi_j) - B_ij*(Vr_i Vr_j + Vi_i Vi_j)
    P_calc_i = scatter_add(m_ij^P, i)          # aggregate = KCL power balance
    Q_calc_i = scatter_add(m_ij^Q, i)
    dP_i = P_inj_i - P_calc_i                 # power mismatch (physics residual)
    dQ_i = Q_inj_i - Q_calc_i
    h_i ← h_i + MLP_update(h_i, dP_i, dQ_i)  # learned voltage correction

  y_vm, y_va = MLP_out(h)                     # final decode

Key difference from GAT:
- Messages encode ACTUAL power contributions (Ybus physics), not learned attention
- Each iteration refines the voltage estimate like a learned Newton-Raphson step
- Even with few samples, the model benefits from built-in physics inductive bias
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsGNN(nn.Module):
    """
    Physics-aware iterative GNN for power flow prediction.

    Args:
        Ybus_G (np.ndarray): conductance matrix [n, n]
        Ybus_B (np.ndarray): susceptance matrix [n, n]
        n_buses (int): number of buses
        in_channels (int): input feature dimension per node (default 5)
        edge_dim (int): edge feature dimension (default 4)
        hidden_channels (int): hidden state dimension
        n_iters (int): number of physics message passing iterations
        dropout (float): dropout rate
    """

    def __init__(self, Ybus_G, Ybus_B, n_buses,
                 in_channels=5, edge_dim=4,
                 hidden_channels=64, n_iters=4, dropout=0.1,
                 ybus_mode="known", edge_attr=None):
        """
        Args:
            ybus_mode: "known"   – Ybus fixed (standard PINN)
                       "unknown" – G_nz, B_nz learnable from scratch
                                   (B_nz constrained via softplus; init from edge_attr if given)
        """
        super().__init__()
        self.n_buses = n_buses
        self.n_iters = n_iters
        self.ybus_mode = ybus_mode

        G_t = torch.tensor(Ybus_G, dtype=torch.float32)
        B_t = torch.tensor(Ybus_B, dtype=torch.float32)

        # Precompute sparse indices (shared for both modes)
        mask = (G_t.abs() > 1e-12) | (B_t.abs() > 1e-12)
        nz = mask.nonzero(as_tuple=False)
        self.register_buffer("nz_rows", nz[:, 0])
        self.register_buffer("nz_cols", nz[:, 1])

        if ybus_mode == "known":
            # Fixed Ybus — register as non-trainable buffers
            self.register_buffer("Ybus_G", G_t)
            self.register_buffer("Ybus_B", B_t)
            self.register_buffer("G_nz", G_t[nz[:, 0], nz[:, 1]])
            self.register_buffer("B_nz", B_t[nz[:, 0], nz[:, 1]])

        elif ybus_mode == "unknown":
            # Learnable Ybus with correct diagonal/off-diagonal treatment:
            #   Off-diagonal B_ij > 0 (inductive lines) → softplus constraint
            #   Diagonal     B_ii   can be negative     → unconstrained
            nnz = nz.shape[0]
            is_diag = (nz[:, 0] == nz[:, 1])          # boolean mask for diagonal entries
            self.register_buffer("_is_diag", is_diag)

            G_nz_init = G_t[nz[:, 0], nz[:, 1]].clone()
            B_nz_init = B_t[nz[:, 0], nz[:, 1]].clone()

            # G: fully unconstrained (G values can be any sign)
            self.G_nz_raw = nn.Parameter(G_nz_init)

            # B off-diagonal: softplus (B_ij > 0 for inductive lines)
            B_off_init = B_nz_init.clone()
            B_off_init[is_diag] = 0.0  # diagonal handled separately
            B_pos = B_off_init.clamp(min=1e-4)
            B_raw_init = torch.log(torch.expm1(B_pos).clamp(min=1e-6))
            self.B_offdiag_raw = nn.Parameter(B_raw_init)

            # B diagonal: unconstrained (includes negative shunt susceptances)
            self.B_diag_raw = nn.Parameter(B_nz_init[is_diag].clone())

            # Store reference for regularization
            self.register_buffer("G_nz_phys", G_nz_init.detach())
            self.register_buffer("B_nz_phys", B_nz_init.detach())
        else:
            raise ValueError(f"ybus_mode must be 'known' or 'unknown', got {ybus_mode}")

        # ── Initial encoder: x → h ────────────────────────────────────────
        self.encoder = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.LayerNorm(hidden_channels),
            nn.Linear(hidden_channels, hidden_channels),
        )

        # ── Voltage decoder (shared across iterations) ────────────────────
        # h → (Vr, Vi) estimate in physical per-unit space
        # Initialized near flat start (Vr≈1, Vi≈0)
        self.volt_dec = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.Tanh(),
            nn.Linear(hidden_channels // 2, 2),
        )

        # ── Per-iteration update: (h_i, dP_i, dQ_i) → delta_h ───────────
        # Shared weights across all iterations (parameter efficient)
        self.update = nn.Sequential(
            nn.Linear(hidden_channels + 2, hidden_channels * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_channels * 2),
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.LayerNorm(hidden_channels),
        )

        # ── Output heads (same interface as GNNPowerFlow) ─────────────────
        self.mlp_vm = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )
        self.mlp_va = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels * 3),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_channels * 3, hidden_channels * 2),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )
        self.va_skip = nn.Sequential(
            nn.Linear(2, hidden_channels), nn.ReLU(),
            nn.Linear(hidden_channels, 1),
        )
        self.mlp_branch = nn.Sequential(
            nn.Linear(hidden_channels * 2 + edge_dim, hidden_channels),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, 2),
        )

    def _get_G_B_nz(self):
        """Return current (G_nz, B_nz) — fixed for known mode, learned for unknown."""
        if self.ybus_mode == "known":
            return self.G_nz, self.B_nz
        # unknown: learnable parameters with correct diagonal/off-diagonal treatment
        G_nz = self.G_nz_raw
        # B: off-diagonal via softplus (>0), diagonal unconstrained
        B_nz = torch.zeros_like(G_nz)
        off_mask = ~self._is_diag
        B_nz[off_mask] = torch.nn.functional.softplus(self.B_offdiag_raw[off_mask])
        B_nz[self._is_diag] = self.B_diag_raw
        return G_nz, B_nz

    def _physics_mismatch(self, Vr, Vi, p_pu, q_pu, batch=None):
        """
        Compute power mismatch (dP, dQ) = (P_inj - P_calc, Q_inj - Q_calc)
        using the sparse Ybus indices.  O(nnz) per call.
        """
        n_total = Vr.shape[0]
        rows, cols = self.nz_rows, self.nz_cols
        G_nz, B_nz = self._get_G_B_nz()

        if batch is not None:
            # All graphs share the same topology; map local indices to global.
            # Use actual per-graph node counts to handle variable-size batches.
            n_g = int(batch.max().item()) + 1
            counts = torch.bincount(batch, minlength=n_g)
            offset = torch.cat([
                torch.zeros(1, dtype=torch.long, device=Vr.device),
                counts.cumsum(0)[:-1],
            ])
            rows_g = (rows.unsqueeze(0) + offset.unsqueeze(1)).flatten()
            cols_g = (cols.unsqueeze(0) + offset.unsqueeze(1)).flatten()
            G_nz_g = G_nz.repeat(n_g)
            B_nz_g = B_nz.repeat(n_g)
        else:
            rows_g, cols_g = rows, cols
            G_nz_g, B_nz_g = G_nz, B_nz

        # Rectangular power contributions (BNN bilinear form)
        Vr_i = Vr[rows_g]; Vi_i = Vi[rows_g]
        Vr_j = Vr[cols_g]; Vi_j = Vi[cols_g]

        yy = Vr_i * Vr_j + Vi_i * Vi_j   # Vr_i*Vr_j + Vi_i*Vi_j
        yw = Vi_i * Vr_j - Vr_i * Vi_j   # Vi_i*Vr_j - Vr_i*Vi_j

        P_contrib = yy * G_nz_g + yw * B_nz_g
        Q_contrib = yw * G_nz_g - yy * B_nz_g

        P_calc = torch.zeros(n_total, device=Vr.device, dtype=Vr.dtype
                             ).scatter_add(0, rows_g, P_contrib)
        Q_calc = torch.zeros(n_total, device=Vr.device, dtype=Vr.dtype
                             ).scatter_add(0, rows_g, Q_contrib)

        dP = p_pu - P_calc
        dQ = q_pu - Q_calc
        return dP, dQ

    def forward(self, x, edge_index, edge_attr, batch=None,
                slack_mask=None, va_ref_norm=None, n_orig_edges=None,
                p_pu=None, q_pu=None):
        """
        Args:
            x: [n, in_channels] normalized node features
            edge_index: [2, 2E] bidirectional edge indices
            edge_attr: [2E, edge_dim] edge attributes
            p_pu, q_pu: [n] physical per-unit power injections (for physics messages)
                        If None, physics mismatch step is skipped (pure encoder mode)
        Returns:
            y_vm: [n] normalized voltage magnitude predictions
            y_va: [n] normalized voltage angle predictions
            y_branch: [2E, 2] branch flow predictions (P_from, Q_from)
        """
        # ── Initial encoding ──────────────────────────────────────────────
        h = self.encoder(x)  # [n, hidden]

        # ── Physics iterations ────────────────────────────────────────────
        if p_pu is not None and q_pu is not None:
            for _ in range(self.n_iters):
                # Decode current h to voltage estimate (physical per-unit)
                V = self.volt_dec(h)          # [n, 2]
                Vr = 1.0 + V[:, 0]           # near flat start: Vr ≈ 1
                Vi = V[:, 1]                  # near flat start: Vi ≈ 0

                # Physics mismatch: how far is current estimate from power balance
                dP, dQ = self._physics_mismatch(Vr, Vi, p_pu, q_pu, batch)

                # Learned correction: residual update of hidden state
                mismatch = torch.stack([dP, dQ], dim=-1)          # [n, 2]
                delta_h = self.update(torch.cat([h, mismatch], dim=-1))
                h = h + delta_h  # residual connection

        # ── Final decode ──────────────────────────────────────────────────
        y_vm = self.mlp_vm(h).squeeze(-1)
        y_va = self.mlp_va(h).squeeze(-1) + self.va_skip(x[:, :2]).squeeze(-1)

        if slack_mask is not None and va_ref_norm is not None:
            ref = (va_ref_norm if (va_ref_norm.dim() == 0 or va_ref_norm.numel() == 1)
                   else va_ref_norm[0])
            y_va = torch.where(slack_mask, ref.to(y_va.dtype).expand_as(y_va), y_va)

        branch_feat = torch.cat([h[edge_index[0]], h[edge_index[1]], edge_attr], dim=-1)
        y_branch = self.mlp_branch(branch_feat)

        return y_vm, y_va, y_branch
