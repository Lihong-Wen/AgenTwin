"""
TransformerCPMGenerator: our method's base.

Architecture:
  per-visit features + baseline -> linear projection -> [B, T, D]
  -> causal TransformerEncoder
  -> per-modality decoder heads
  + CPM (cross-modality causality) auxiliary heads:
      - AE_t latent  -> next-step Conmed
      - Treatment_t  -> next-step AE
      - Conmed_t     -> next-step AE
      - Lab_t        -> next-step AE

CPM follows TWIN (Das'23) extended from 2 to 4 modalities. Auxiliary heads use
modality-specific projections of the shared latent so cross-modality info is
not just trivially passed through.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import (
    BaseGenerator, D_VISIT, D_BASELINE,
    D_AE, D_CM, D_TX, D_LAB, D_LAB_GRADE, D_DT,
)


def causal_mask(T: int, device) -> torch.Tensor:
    return torch.triu(torch.ones(T, T, device=device), diagonal=1).bool()


class PositionalEncoding(nn.Module):
    def __init__(self, d: int, max_len: int = 200):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TransformerCPMGenerator(BaseGenerator):
    def __init__(self,
                 d_model: int = 128,
                 n_heads: int = 4,
                 n_layers: int = 4,
                 dropout: float = 0.1,
                 cpm_weight: float = 0.5,
                 use_cpm: bool = True,
                 use_time: bool = True,
                 use_protocol: bool = False,
                 protocol_emb_dim: int = 64,
                 protocol_encoder_type: str = "tfidf",  # "tfidf" or "structured"
                 react_decoder: str = "none"):  # "none" | "mlp" | "film" (exp 3)
        super().__init__()
        self.cpm_weight = cpm_weight
        self.use_cpm = use_cpm
        self.use_time = use_time
        self.use_protocol = use_protocol
        self.react_decoder = react_decoder
        in_dim = D_VISIT + D_BASELINE
        if use_protocol:
            if protocol_encoder_type == "structured":
                from .protocol_encoder import StructuredProtocolEncoder
                self.protocol_encoder = StructuredProtocolEncoder(d_model=d_model, dropout=dropout)
            elif protocol_encoder_type == "clinical_bert":
                from .protocol_encoder import ClinicalBertProtocolEncoder
                self.protocol_encoder = ClinicalBertProtocolEncoder(d_model=d_model, dropout=dropout)
            else:  # tfidf default
                from .protocol_encoder import ProtocolEncoder
                self.protocol_encoder = ProtocolEncoder(d_model=d_model, d_emb=protocol_emb_dim, dropout=dropout)
            in_dim += d_model

        self.input_proj = nn.Linear(in_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

        # Treatment-conditioned reaction decoder (exp 3): the planned next-step
        # treatment modulates the latent that feeds the reaction heads (AE / grade /
        # Conmed / Lab), so arm swaps actually propagate. Tx / Δt heads keep the raw
        # latent. V1 (raw concat -> linear head) was too weak; these are stronger.
        if react_decoder == "mlp":
            self.tx_embed = nn.Sequential(nn.Linear(D_TX, d_model), nn.GELU())
            self.react_mlp = nn.Sequential(
                nn.Linear(d_model * 2, d_model), nn.GELU(),
                nn.Linear(d_model, d_model))
        elif react_decoder == "film":
            self.tx_film = nn.Linear(D_TX, d_model * 2)  # -> (gamma, beta)

        # Main decoder heads (next-step prediction)
        self.head_ae = nn.Linear(d_model, D_AE)
        self.head_ae_grade = nn.Linear(d_model, D_AE * 4)  # per-SOC ordinal grade g1..g4 (exp 2)
        self.head_cm = nn.Linear(d_model, D_CM)
        self.head_tx = nn.Linear(d_model, D_TX)
        self.head_lab = nn.Linear(d_model, D_LAB * D_LAB_GRADE)
        self.head_dt = nn.Linear(d_model, D_DT)

        # CPM auxiliary projections (modality-specific lenses on the latent)
        self.cpm_ae_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU())
        self.cpm_cm_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU())
        self.cpm_tx_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU())
        self.cpm_lab_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU())
        # CPM heads (predict another modality)
        self.cpm_ae_to_cm   = nn.Linear(d_model, D_CM)
        self.cpm_tx_to_ae   = nn.Linear(d_model, D_AE)
        self.cpm_cm_to_ae   = nn.Linear(d_model, D_AE)
        self.cpm_lab_to_ae  = nn.Linear(d_model, D_AE)

    def _flatten_visit(self, batch: dict) -> torch.Tensor:
        return torch.cat([
            batch["ae"], batch["cm"], batch["tx"],
            batch["lab_val"], batch["lab_grade"].flatten(-2, -1),
            batch["lab_mask"], batch["dt"] if self.use_time else torch.zeros_like(batch["dt"]),
        ], dim=-1)

    def encode_history(self, batch: dict) -> torch.Tensor:
        x = self._flatten_visit(batch)
        bl = batch["baseline"].unsqueeze(1).expand(-1, x.size(1), -1)
        cat_inputs = [x, bl]
        if self.use_protocol:
            # protocol embedding is patient-constant; broadcast over visits
            prot = self.protocol_encoder(batch["trial"])           # [B, d_model]
            prot_b = prot.unsqueeze(1).expand(-1, x.size(1), -1)   # [B, T, d_model]
            cat_inputs.append(prot_b)
        z = self.input_proj(torch.cat(cat_inputs, dim=-1))         # [B, T, d_model]
        z = self.pos_enc(z)
        T = z.size(1)
        cmask = causal_mask(T, z.device)
        # padding mask: True for positions to ignore (i.e. mask=0)
        pad_mask = batch["mask"] == 0   # [B, T]
        latent = self.encoder(z, mask=cmask, src_key_padding_mask=pad_mask)
        return latent

    def forward(self, batch: dict) -> dict:
        latent = self.encode_history(batch)
        next_tx = None
        if self.react_decoder != "none":
            # next_tx[:, t] = treatment of the visit being predicted (t+1). The agent
            # appends the planned visit (with its arm's treatment) last, so the
            # position-(T-2) prediction conditions on the planned treatment.
            tx = batch["tx"]
            next_tx = torch.zeros_like(tx)
            next_tx[:, :-1] = tx[:, 1:]
        return self.predict_next(latent, next_tx=next_tx)

    def _react_latent(self, latent: torch.Tensor, next_tx: torch.Tensor) -> torch.Tensor:
        """Treatment-conditioned latent for the reaction heads (exp 3)."""
        if self.react_decoder == "none" or next_tx is None:
            return latent
        if self.react_decoder == "mlp":
            tx_e = self.tx_embed(next_tx)
            return self.react_mlp(torch.cat([latent, tx_e], dim=-1))
        if self.react_decoder == "film":
            gamma, beta = self.tx_film(next_tx).chunk(2, dim=-1)
            return gamma * latent + beta
        return latent

    def predict_next(self, latent: torch.Tensor, next_tx: torch.Tensor = None) -> dict:
        B, T, _ = latent.shape
        if self.react_decoder != "none" and next_tx is None:
            next_tx = torch.zeros(B, T, D_TX, device=latent.device, dtype=latent.dtype)
        rl = self._react_latent(latent, next_tx)  # reaction heads see treatment-conditioned latent
        out = {
            "ae_logits":     self.head_ae(rl),
            "ae_grade_logits": self.head_ae_grade(rl).view(B, T, D_AE, 4),
            "cm_logits":     self.head_cm(rl),
            "tx_logits":     self.head_tx(latent),
            "lab_grade_logits": self.head_lab(rl).view(B, T, D_LAB, D_LAB_GRADE),
            "dt_pred":       self.head_dt(latent),
        }
        if self.use_cpm:
            out["_cpm_ae_to_cm"]  = self.cpm_ae_to_cm(self.cpm_ae_proj(latent))
            out["_cpm_tx_to_ae"]  = self.cpm_tx_to_ae(self.cpm_tx_proj(latent))
            out["_cpm_cm_to_ae"]  = self.cpm_cm_to_ae(self.cpm_cm_proj(latent))
            out["_cpm_lab_to_ae"] = self.cpm_lab_to_ae(self.cpm_lab_proj(latent))
        return out

    def loss(self, batch: dict, predictions: dict) -> dict:
        # Main loss = parent's standard next-step BCE/CE/MSE
        main = super().loss(batch, predictions)

        if not self.use_cpm:
            return main

        # CPM auxiliary loss
        mask = batch["mask"][:, 1:]
        ae_tgt = batch["ae"][:, 1:]
        cm_tgt = batch["cm"][:, 1:]
        m = mask.unsqueeze(-1).float()
        bce = F.binary_cross_entropy_with_logits

        def _cpm(logits_full, tgt, dim):
            logits = logits_full[:, :-1]
            return (bce(logits, tgt, reduction="none") * m).sum() / (m.sum() * dim + 1e-8)

        cpm_ae_to_cm = _cpm(predictions["_cpm_ae_to_cm"], cm_tgt, D_CM)
        cpm_tx_to_ae = _cpm(predictions["_cpm_tx_to_ae"], ae_tgt, D_AE)
        cpm_cm_to_ae = _cpm(predictions["_cpm_cm_to_ae"], ae_tgt, D_AE)
        cpm_lab_to_ae = _cpm(predictions["_cpm_lab_to_ae"], ae_tgt, D_AE)
        cpm = (cpm_ae_to_cm + cpm_tx_to_ae + cpm_cm_to_ae + cpm_lab_to_ae) / 4.0

        main["loss"] = main["loss"] + self.cpm_weight * cpm
        main["cpm"] = cpm.detach()
        return main
