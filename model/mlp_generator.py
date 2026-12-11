"""
MLPGenerator: simplest baseline.

No sequence modeling. Each visit's prediction depends only on:
  - current visit's modalities
  - patient baseline
  - (optional) protocol embedding

Used as a sanity floor for any sequence-aware architecture.
"""
import torch
import torch.nn as nn
from .base import (
    BaseGenerator, D_VISIT, D_BASELINE,
    D_AE, D_CM, D_TX, D_LAB, D_LAB_GRADE, D_DT,
)


class MLPGenerator(BaseGenerator):
    def __init__(self, hidden: int = 128):
        super().__init__()
        in_dim = D_VISIT + D_BASELINE
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.1),
        )
        self.head_ae = nn.Linear(hidden, D_AE)
        self.head_cm = nn.Linear(hidden, D_CM)
        self.head_tx = nn.Linear(hidden, D_TX)
        self.head_lab = nn.Linear(hidden, D_LAB * D_LAB_GRADE)
        self.head_dt = nn.Linear(hidden, D_DT)

    def _flatten_visit(self, batch: dict) -> torch.Tensor:
        """[B, T, D_VISIT]"""
        return torch.cat([
            batch["ae"], batch["cm"], batch["tx"],
            batch["lab_val"], batch["lab_grade"].flatten(-2, -1),
            batch["lab_mask"], batch["dt"],
        ], dim=-1)

    def encode_history(self, batch: dict) -> torch.Tensor:
        x = self._flatten_visit(batch)                       # [B, T, D_VISIT]
        bl = batch["baseline"].unsqueeze(1).expand(-1, x.size(1), -1)  # [B, T, D_BASE]
        h = self.encoder(torch.cat([x, bl], dim=-1))         # [B, T, hidden]
        return h

    def predict_next(self, latent: torch.Tensor) -> dict:
        B, T, _ = latent.shape
        return {
            "ae_logits":     self.head_ae(latent),
            "cm_logits":     self.head_cm(latent),
            "tx_logits":     self.head_tx(latent),
            "lab_grade_logits": self.head_lab(latent).view(B, T, D_LAB, D_LAB_GRADE),
            "dt_pred":       self.head_dt(latent),
        }
