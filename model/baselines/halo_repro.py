"""
HALO-lite baseline (Theodorou et al. Nature Communications 2023).

The original HALO is a hierarchical autoregressive language model over EHR
codes, with two levels: (i) an inter-visit transformer that produces a
visit-level latent from the previous visits, and (ii) an intra-visit
transformer that autoregressively predicts the codes within the next visit
conditioned on the visit-level latent.

We faithfully reproduce the two-level structure adapted to our 4-trial
unified-vocabulary representation:

  Visit code tokenization
    Each visit -> sequence of "code tokens" by concatenating:
      [BOV] AE_codes... CM_codes... TX_codes... LAB_codes... [EOV]
    where each code is a learned embedding of (modality_type, code_index).
    Visits with no codes still have BOV+EOV.

  Inter-visit transformer
    Sequence of visit-level summaries (mean-pooled code embeddings + Δt
    embedding + baseline) -> causal transformer -> per-position visit
    latent.

  Intra-visit transformer
    Conditioned on the visit-level latent of the previous step, the
    intra-visit decoder predicts each code position autoregressively.

For training compatibility with the BaseGenerator interface, we provide
a per-modality decoder readout from the visit-level latent (predict_next)
that matches the {ae,cm,tx,lab_grade,dt}_logits shapes expected by the
shared loss in BaseGenerator. The autoregressive intra-visit head is an
*auxiliary* loss (mirroring HALO's hierarchical generation) and contributes
to the main loss with weight halo_weight (default 0.5).

Reference:
  Theodorou, Xiao, Sun, Liu (2023). "HALO: Hierarchical Autoregressive
  Language Model for Synthesizing Realistic and Privacy-Preserving Patient
  Records." Nature Communications.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..base import (
    BaseGenerator, D_VISIT, D_BASELINE,
    D_AE, D_CM, D_TX, D_LAB, D_LAB_GRADE,
)


def causal_mask(T, device):
    return torch.triu(torch.ones(T, T, device=device), diagonal=1).bool()


def sinusoidal_pe(L, d, device):
    pos = torch.arange(L, device=device).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2, device=device).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(L, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
    return pe


class HALOReproGenerator(BaseGenerator):
    """Two-level (inter-visit + intra-visit) autoregressive EHR LM."""

    # Code-token vocabulary: AE (24) + CM (15) + Tx (9) + Lab*Grade slots (9)
    # plus BOV/EOV/PAD specials.
    # We treat each lab as a single "code" with a categorical grade head separately.
    BOV = D_AE + D_CM + D_TX + D_LAB     # 57
    EOV = BOV + 1                          # 58
    PAD = EOV + 1                          # 59
    VOCAB = PAD + 1                        # 60

    def __init__(self,
                 d_model: int = 96,
                 n_inter_layers: int = 2,
                 n_intra_layers: int = 2,
                 n_heads: int = 4,
                 max_codes_per_visit: int = 30,
                 dropout: float = 0.1,
                 halo_weight: float = 0.5):
        super().__init__()
        self.d_model = d_model
        self.max_codes_per_visit = max_codes_per_visit
        self.halo_weight = halo_weight

        # Code embedding for the intra-visit autoregressive head
        self.code_emb = nn.Embedding(self.VOCAB, d_model)
        # Visit-summary embedding from a multi-hot view of the visit
        self.visit_in = nn.Linear(D_VISIT + D_BASELINE, d_model)

        layer_inter = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=d_model*4,
                                                  dropout=dropout, batch_first=True, activation="gelu")
        self.inter = nn.TransformerEncoder(layer_inter, num_layers=n_inter_layers)

        layer_intra = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=d_model*4,
                                                  dropout=dropout, batch_first=True, activation="gelu")
        self.intra = nn.TransformerEncoder(layer_intra, num_layers=n_intra_layers)

        # Per-modality decoder heads from inter-visit latent (BaseGenerator compat)
        self.dec_ae   = nn.Linear(d_model, D_AE)
        self.dec_cm   = nn.Linear(d_model, D_CM)
        self.dec_tx   = nn.Linear(d_model, D_TX)
        self.dec_lab  = nn.Linear(d_model, D_LAB * D_LAB_GRADE)
        self.dec_dt   = nn.Linear(d_model, 1)

        # Intra-visit code head: from intra latent predict next code id
        self.code_head = nn.Linear(d_model, self.VOCAB)

    # ---------- visit code tokenization (vectorized) ----------
    @torch.no_grad()
    def _tokenize_visits(self, ae, cm, tx, lab_grade, lab_mask):
        """Vectorized tokenizer: convert per-position visits to code-token
        sequences for the intra-visit head. No Python loops; runs entirely
        on the device of the input tensors.

        Returns code_seq [B, T, max_codes] long, layout per (b,t):
          [BOV, code_0, code_1, ..., EOV, PAD, PAD, ...]
        where code_i are the active multi-hot indices in order
        AE | CM | Tx | Lab(masked), capped at max_codes - 2 active codes.
        """
        B, T = ae.shape[:2]
        dev = ae.device
        L = self.max_codes_per_visit
        K = D_AE + D_CM + D_TX + D_LAB                              # 24+15+9+9 = 57

        # Concat into a single binary mask over codes [B, T, K]
        active = torch.cat([
            (ae > 0.5),
            (cm > 0.5),
            (tx > 0.5),
            (lab_mask > 0.5),
        ], dim=-1).long()                                            # [B, T, K]

        code_ids = torch.arange(K, device=dev).view(1, 1, K)         # [1, 1, K]
        # For active positions keep the code id; for inactive positions assign
        # a large sentinel so they sort to the end.
        SENT = K + 1
        code_or_sent = torch.where(active.bool(),
                                     code_ids.expand(B, T, K),
                                     torch.full_like(active, SENT))

        # Sort along the K axis: active code ids ascending, sentinels at the end
        sorted_codes, _ = code_or_sent.sort(dim=-1)                  # [B, T, K]

        # Active count per (b, t), capped at L - 2 (slot 0 = BOV, slot for EOV)
        n_active = active.sum(dim=-1).clamp(max=L - 2)               # [B, T]

        # Fill the output sequence
        seq = torch.full((B, T, L), self.PAD, dtype=torch.long, device=dev)
        seq[:, :, 0] = self.BOV

        # Codes in positions 1 .. L-2 (clamp so we use first L-2 sorted slots)
        n_slots = L - 2
        codes_to_place = sorted_codes[:, :, :n_slots]                # [B, T, n_slots]
        pos_idx = torch.arange(n_slots, device=dev).view(1, 1, n_slots)
        valid = (pos_idx < n_active.unsqueeze(-1))                   # [B, T, n_slots]
        seq[:, :, 1:1 + n_slots] = torch.where(valid, codes_to_place,
                                                 torch.full_like(codes_to_place, self.PAD))

        # Place EOV at position (1 + n_active), clamped within bounds
        eov_pos = (1 + n_active).clamp(max=L - 1)                    # [B, T]
        b_idx = torch.arange(B, device=dev).view(B, 1).expand(B, T)
        t_idx = torch.arange(T, device=dev).view(1, T).expand(B, T)
        seq[b_idx, t_idx, eov_pos] = self.EOV

        return seq

    def _flatten_visit(self, batch):
        return torch.cat([batch["ae"], batch["cm"], batch["tx"],
                           batch["lab_val"], batch["lab_grade"].flatten(-2, -1),
                           batch["lab_mask"], batch["dt"]], dim=-1)

    # ---------- BaseGenerator hooks ----------
    def encode_history(self, batch):
        x = self._flatten_visit(batch)
        bl = batch["baseline"].unsqueeze(1).expand(-1, x.size(1), -1)
        h = self.visit_in(torch.cat([x, bl], dim=-1))                # [B,T,d]
        T = h.size(1)
        h = h + sinusoidal_pe(T, self.d_model, h.device).unsqueeze(0)
        mask = causal_mask(T, h.device)
        latent = self.inter(h, mask=mask)
        # Stash code-token sequence + raw inputs for intra-visit AR loss
        self._code_seq = self._tokenize_visits(batch["ae"], batch["cm"], batch["tx"],
                                                 batch["lab_grade"], batch["lab_mask"])
        return latent

    def predict_next(self, latent):
        B, T, _ = latent.shape
        return {
            "ae_logits":         self.dec_ae(latent),
            "cm_logits":         self.dec_cm(latent),
            "tx_logits":         self.dec_tx(latent),
            "lab_grade_logits":  self.dec_lab(latent).view(B, T, D_LAB, D_LAB_GRADE),
            "dt_pred":           self.dec_dt(latent),
            "_inter_latent":     latent,
        }

    # ---------- HALO auxiliary loss: intra-visit autoregressive code prediction ----------
    def loss(self, batch, predictions):
        main = super().loss(batch, predictions)

        latent = predictions["_inter_latent"]                         # [B,T,d]
        code_seq = self._code_seq                                     # [B,T,L]
        B, T, L = code_seq.shape
        # For each (b, t), use latent[b, t-1] (previous visit's inter-summary) to
        # autoregressively predict code_seq[b, t]. Skip t=0.
        if T < 2:
            main["cpm"] = torch.tensor(0.0, device=latent.device)
            return main

        prev_latent = latent[:, :-1].reshape(B*(T-1), 1, self.d_model)   # [B*(T-1),1,d]
        codes = code_seq[:, 1:].reshape(B*(T-1), L)                      # [B*(T-1),L]
        code_in = self.code_emb(codes)                                    # [B*(T-1),L,d]
        # Prepend the inter-visit summary as the first conditioning token
        x = torch.cat([prev_latent, code_in[:, :-1]], dim=1)              # [B*(T-1),L,d]
        x = x + sinusoidal_pe(L, self.d_model, x.device).unsqueeze(0)
        mask = causal_mask(L, x.device)
        h = self.intra(x, mask=mask)
        logits = self.code_head(h)                                        # [B*(T-1),L,VOCAB]
        # Targets: codes[:,0:L] (the very first target is BOV which the model is given as init — predict from latent)
        # Use shift: predict code at position l from latent + codes[:l]
        targets = codes                                                  # [B*(T-1),L]
        # Ignore PAD positions
        ce = F.cross_entropy(logits.reshape(-1, self.VOCAB), targets.reshape(-1),
                              ignore_index=self.PAD, reduction="mean")
        main["loss"] = main["loss"] + self.halo_weight * ce
        main["cpm"] = ce.detach()  # log under the cpm column for compat
        return main


__all__ = ["HALOReproGenerator"]
