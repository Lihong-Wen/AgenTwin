"""
TWIN baseline reproduction (Das et al. KDD'23).

Differences from the original paper, by design:
  - Original TWIN uses BC1 (BIG2-98) only with 100 medications + 50 AEs.
    We adapt to our 4-trial corpus using SOC (24) + ATC L1 (15) + drug class (9)
    + lab (9 + 5 grade) — the same vocabulary as TransformerCPM. This makes
    TWIN comparable head-to-head on our setup.
  - KNN retrieval uses cosine similarity over visit's multi-hot encoding.
  - CPM head: AE-latent → next-step Conmed; Conmed-latent → next-step AE.
  - VAE is single-stream over the full per-visit feature vector (we don't
    split per modality like the original paper, to keep code compact and
    comparable to the other generators in our framework).

Reference:
  Das, Wang, Sun (2023). "TWIN: Personalized Clinical Trial Digital Twin
  Generation." KDD'23.
"""
from __future__ import annotations
from pathlib import Path
import json
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..base import (
    BaseGenerator, D_VISIT, D_BASELINE,
    D_AE, D_CM, D_TX, D_LAB, D_LAB_GRADE,
)


class TWINReproGenerator(BaseGenerator):
    """VAE + retrieval-augmented encoding + CPM, in our shared framework."""
    def __init__(self,
                 d_latent: int = 64,
                 d_hidden: int = 128,
                 n_neighbors: int = 3,
                 cpm_weight: float = 0.5,
                 kl_weight: float = 0.01,
                 use_cpm: bool = True,
                 use_retrieval: bool = True):
        super().__init__()
        self.d_latent = d_latent
        self.n_neighbors = n_neighbors
        self.cpm_weight = cpm_weight
        self.kl_weight = kl_weight
        self.use_cpm = use_cpm
        self.use_retrieval = use_retrieval

        in_dim = D_VISIT + D_BASELINE

        # VAE encoder: x -> (mu, logvar)
        self.enc = nn.Sequential(
            nn.Linear(in_dim, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, d_hidden), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(d_hidden, d_latent)
        self.fc_logvar = nn.Linear(d_hidden, d_latent)

        # Retrieval-augmented latent fusion
        if use_retrieval:
            self.retrieval_attn = nn.Linear(d_latent, 1)

        # Decoder: z -> reconstruction logits per modality + dt
        self.dec_shared = nn.Sequential(
            nn.Linear(d_latent, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, d_hidden), nn.ReLU(),
        )
        self.dec_ae   = nn.Linear(d_hidden, D_AE)
        self.dec_cm   = nn.Linear(d_hidden, D_CM)
        self.dec_tx   = nn.Linear(d_hidden, D_TX)
        self.dec_lab  = nn.Linear(d_hidden, D_LAB * D_LAB_GRADE)
        self.dec_dt   = nn.Linear(d_hidden, 1)

        # CPM heads (cross-modality, like TWIN paper)
        if use_cpm:
            self.cpm_ae_to_cm = nn.Sequential(nn.Linear(d_latent + D_TX, d_hidden), nn.ReLU(),
                                              nn.Linear(d_hidden, D_CM))
            self.cpm_cm_to_ae = nn.Sequential(nn.Linear(d_latent + D_TX, d_hidden), nn.ReLU(),
                                              nn.Linear(d_hidden, D_AE))

    def _flatten_visit(self, batch: dict) -> torch.Tensor:
        return torch.cat([
            batch["ae"], batch["cm"], batch["tx"],
            batch["lab_val"], batch["lab_grade"].flatten(-2, -1),
            batch["lab_mask"], batch["dt"],
        ], dim=-1)

    def _retrieve_knn_indices(self, ae_b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """KNN retrieval within batch using cosine similarity over AE multi-hot.
        For each (i, t), find K most similar visits (j, s) where (j, s) != (i, t).
        Returns indices [B, T, K, 2] with (batch_idx, time_idx).
        Falls back to self if not enough candidates."""
        B, T, _ = ae_b.shape
        flat = ae_b.reshape(B * T, -1)
        flat_mask = mask.reshape(B * T)

        norm = flat / (flat.norm(dim=-1, keepdim=True) + 1e-8)
        sim = norm @ norm.T  # [BT, BT]

        # Mask out self and pad positions
        eye = torch.eye(B * T, device=ae_b.device).bool()
        sim = sim.masked_fill(eye, -1e9)
        # Mask columns where target is padded
        sim = sim.masked_fill(~flat_mask.bool().unsqueeze(0), -1e9)

        topk = sim.topk(self.n_neighbors, dim=-1).indices  # [BT, K]
        # Convert flat indices back to (b, t)
        b_idx = topk // T
        t_idx = topk % T
        return torch.stack([b_idx, t_idx], dim=-1).reshape(B, T, self.n_neighbors, 2)

    def encode_history(self, batch: dict) -> torch.Tensor:
        x = self._flatten_visit(batch)
        bl = batch["baseline"].unsqueeze(1).expand(-1, x.size(1), -1)
        h = self.enc(torch.cat([x, bl], dim=-1))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(-10, 10)

        if self.training:
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        else:
            z = mu

        # Retrieval-augmented fusion
        if self.use_retrieval and z.size(0) * z.size(1) > self.n_neighbors:
            idx = self._retrieve_knn_indices(batch["ae"], batch["mask"])  # [B, T, K, 2]
            B, T, K, _ = idx.shape
            b_i = idx[..., 0]  # [B,T,K]
            t_i = idx[..., 1]
            neigh_z = z[b_i, t_i]  # [B, T, K, d_latent]
            # Attention weight per neighbor
            w = self.retrieval_attn(neigh_z).softmax(dim=2)  # [B, T, K, 1]
            fused = (neigh_z * w).sum(dim=2)
            z = 0.5 * z + 0.5 * fused

        # Stash mu/logvar for KL loss
        self._last_mu = mu
        self._last_logvar = logvar
        return z

    def predict_next(self, latent: torch.Tensor) -> dict:
        h = self.dec_shared(latent)
        B, T, _ = latent.shape
        out = {
            "ae_logits":     self.dec_ae(h),
            "cm_logits":     self.dec_cm(h),
            "tx_logits":     self.dec_tx(h),
            "lab_grade_logits": self.dec_lab(h).view(B, T, D_LAB, D_LAB_GRADE),
            "dt_pred":       self.dec_dt(h),
            "_z": latent,
        }
        return out

    def loss(self, batch: dict, predictions: dict) -> dict:
        # Standard next-step loss (parent class)
        main = super().loss(batch, predictions)

        # KL divergence (latent regularization)
        mu = self._last_mu
        logvar = self._last_logvar
        m = batch["mask"].unsqueeze(-1).float()
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1, keepdim=True)
        kl = (kl * m).sum() / (m.sum() + 1e-8)
        main["loss"] = main["loss"] + self.kl_weight * kl
        main["kl"] = kl.detach()

        # CPM: latent_t + treatment_t -> next-step opposite modality
        if self.use_cpm:
            z = predictions["_z"]
            tx = batch["tx"]
            mask = batch["mask"][:, 1:]
            ae_tgt = batch["ae"][:, 1:]
            cm_tgt = batch["cm"][:, 1:]
            mm = mask.unsqueeze(-1).float()

            inp_t = torch.cat([z, tx], dim=-1)
            cpm_cm = self.cpm_ae_to_cm(inp_t)[:, :-1]
            cpm_ae = self.cpm_cm_to_ae(inp_t)[:, :-1]
            bce = F.binary_cross_entropy_with_logits
            cpm_loss = ((bce(cpm_cm, cm_tgt, reduction="none") * mm).sum() / (mm.sum() * D_CM + 1e-8)
                        + (bce(cpm_ae, ae_tgt, reduction="none") * mm).sum() / (mm.sum() * D_AE + 1e-8)) / 2
            main["loss"] = main["loss"] + self.cpm_weight * cpm_loss
            main["cpm"] = cpm_loss.detach()

        return main
