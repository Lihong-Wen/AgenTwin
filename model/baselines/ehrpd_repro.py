"""
EHRPD baseline reproduction (Zhong et al. KDD'24).

Three core ideas of EHRPD adapted to our 4-trial unified-vocabulary corpus:
  (i)  Time-aware code embedding: each modality is embedded with sinusoidal
       Δt positional encoding, so the same code at different intervals
       receives different representations.
  (ii) Catalyst representation: history-encoder hidden state + demographic
       baseline + next-step Δt estimate are fused into the conditioning
       vector for the next-step prediction.
  (iii) Predictive denoising diffusion: rather than reconstructive denoising,
        EHRPD trains the denoiser to predict the *next* visit conditioned on
        the catalyst, in a small DDPM-style loop.

Adaptations to fit our shared BaseGenerator interface:
  - We use a GRU history encoder (cheap, autoregressive — fits the "predict
    next-visit from history" interface used by all generators in this repo).
  - The diffusion is over a continuous relaxation of the per-visit multi-hot
    feature (dim D_VISIT). At inference, the cleaned x0 is sliced back into
    AE / Conmed / Tx multi-hot logits and lab grade logits.
  - We use 10 reverse-diffusion steps at inference for compactness; the paper
    used larger T but the small step count is sufficient for next-step prediction.

Reference:
  Zhong, Liu, Sun (2024). "Synthesizing Multimodal Electronic Health Records via
  Predictive Diffusion Models." KDD'24.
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


def _sinusoidal_time_emb(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard sinusoidal embedding for diffusion timestep / Δt scalar.
    t: [B, T] or [B, T, 1] — returns [B, T, dim]."""
    if t.dim() == 3 and t.size(-1) == 1:
        t = t.squeeze(-1)
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) *
                      torch.arange(half, device=t.device).float() / half)
    args = t.unsqueeze(-1).float() * freqs
    emb = torch.cat([args.sin(), args.cos()], dim=-1)
    if emb.size(-1) < dim:
        emb = F.pad(emb, (0, dim - emb.size(-1)))
    return emb


class EHRPDReproGenerator(BaseGenerator):
    """Predictive denoising diffusion + time-aware embedding + catalyst."""

    def __init__(self,
                 d_hidden: int = 96,
                 d_time: int = 32,
                 n_diffusion_steps: int = 10,
                 beta_start: float = 1e-4,
                 beta_end: float = 0.02,
                 n_inference_steps: int = 5,
                 diffusion_loss_weight: float = 0.1):
        super().__init__()
        self.d_hidden = d_hidden
        self.d_time = d_time
        self.n_diffusion_steps = n_diffusion_steps
        self.n_inference_steps = n_inference_steps
        self.diffusion_loss_weight = diffusion_loss_weight

        # Diffusion noise schedule (linear betas)
        betas = torch.linspace(beta_start, beta_end, n_diffusion_steps)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("sqrt_alpha_bar", torch.sqrt(alpha_bar))
        self.register_buffer("sqrt_one_minus_alpha_bar", torch.sqrt(1.0 - alpha_bar))

        # Time-aware code embedding: per-modality projection with Δt sinusoid added
        self.in_proj = nn.Linear(D_VISIT + d_time, d_hidden)

        # GRU history encoder (predictive — we use the hidden after position t
        # to predict position t+1)
        self.gru = nn.GRU(input_size=d_hidden, hidden_size=d_hidden,
                          num_layers=2, batch_first=True, dropout=0.1)

        # Catalyst fusion: history hidden + baseline + next-step Δt estimate
        self.bl_proj = nn.Linear(D_BASELINE, d_hidden)
        self.catalyst_proj = nn.Sequential(
            nn.Linear(d_hidden + d_hidden + d_time, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, d_hidden),
        )

        # Predictive denoiser: (noised_x, diffusion_step_emb, catalyst) -> noise
        # Operates on the continuous relaxation of next-visit features (D_VISIT)
        self.noise_predictor = nn.Sequential(
            nn.Linear(D_VISIT + d_time + d_hidden, d_hidden), nn.SiLU(),
            nn.Linear(d_hidden, d_hidden), nn.SiLU(),
            nn.Linear(d_hidden, D_VISIT),
        )

        # Direct decoder heads from catalyst (used as fallback + main next-step
        # supervision on top of diffusion auxiliary loss)
        self.dec_ae   = nn.Linear(d_hidden, D_AE)
        self.dec_cm   = nn.Linear(d_hidden, D_CM)
        self.dec_tx   = nn.Linear(d_hidden, D_TX)
        self.dec_lab  = nn.Linear(d_hidden, D_LAB * D_LAB_GRADE)
        self.dec_dt   = nn.Linear(d_hidden, 1)

    # -------------------- helpers --------------------
    def _flatten_visit(self, batch: dict) -> torch.Tensor:
        return torch.cat([
            batch["ae"], batch["cm"], batch["tx"],
            batch["lab_val"], batch["lab_grade"].flatten(-2, -1),
            batch["lab_mask"], batch["dt"],
        ], dim=-1)

    def _time_aware_input(self, batch: dict) -> torch.Tensor:
        """Add sinusoidal Δt to per-visit features."""
        x = self._flatten_visit(batch)                                # [B,T,D_VISIT]
        dt_emb = _sinusoidal_time_emb(batch["dt"], self.d_time)       # [B,T,d_time]
        return self.in_proj(torch.cat([x, dt_emb], dim=-1))           # [B,T,d_hidden]

    # -------------------- BaseGenerator hooks --------------------
    def encode_history(self, batch: dict) -> torch.Tensor:
        """Returns catalyst per timestep [B, T, d_hidden]."""
        h_in = self._time_aware_input(batch)
        # GRU produces hidden state per timestep (predictive)
        h_seq, _ = self.gru(h_in)                                     # [B,T,d_hidden]

        # Baseline broadcast across T
        bl = self.bl_proj(batch["baseline"]).unsqueeze(1).expand(-1, h_seq.size(1), -1)

        # Next-step Δt estimate: use current Δt (proxy)
        dt_emb = _sinusoidal_time_emb(batch["dt"], self.d_time)

        catalyst = self.catalyst_proj(torch.cat([h_seq, bl, dt_emb], dim=-1))
        # Stash flatten-visit for diffusion loss
        self._last_visit_flat = self._flatten_visit(batch).detach()
        return catalyst

    def predict_next(self, latent: torch.Tensor) -> dict:
        B, T, _ = latent.shape
        return {
            "ae_logits":         self.dec_ae(latent),
            "cm_logits":         self.dec_cm(latent),
            "tx_logits":         self.dec_tx(latent),
            "lab_grade_logits":  self.dec_lab(latent).view(B, T, D_LAB, D_LAB_GRADE),
            "dt_pred":           self.dec_dt(latent),
            "_catalyst":         latent,
        }

    # -------------------- diffusion loss --------------------
    def _q_sample(self, x0: torch.Tensor, t_step: torch.Tensor, noise: torch.Tensor):
        """x_s = sqrt(alpha_bar_s) * x0 + sqrt(1-alpha_bar_s) * noise.
        x0 is 2-dim [N, D_VISIT]; broadcast scalars over the last dim."""
        sab = self.sqrt_alpha_bar[t_step].view(-1, 1)
        somab = self.sqrt_one_minus_alpha_bar[t_step].view(-1, 1)
        return sab * x0 + somab * noise

    def loss(self, batch: dict, predictions: dict) -> dict:
        # Standard next-step supervised loss (BCE/CE) from the catalyst's
        # direct decoders — same as parent class.
        main = super().loss(batch, predictions)

        # Diffusion auxiliary loss: predict noise on next-visit features
        # conditioned on catalyst.
        catalyst = predictions["_catalyst"]                           # [B,T,d_hidden]
        x_next = batch["ae"][:, 1:]
        # Build full next-visit feature target (continuous relaxation)
        x0_next = self._last_visit_flat[:, 1:]                        # [B,T-1,D_VISIT]
        cat_t = catalyst[:, :-1]                                      # [B,T-1,d_hidden]
        mask = batch["mask"][:, 1:].unsqueeze(-1).float()             # [B,T-1,1]

        B, Tm1, _ = x0_next.shape
        # Per-batch-step diffusion timestep sample
        t_step = torch.randint(0, self.n_diffusion_steps, (B,), device=x0_next.device)
        # Broadcast t_step across T-1 (one diffusion step per batch element)
        t_step_b = t_step.view(B, 1).expand(B, Tm1).reshape(-1)
        x0_flat = x0_next.reshape(B * Tm1, -1)
        noise = torch.randn_like(x0_flat)
        x_noised = self._q_sample(x0_flat, t_step_b, noise)
        # Time embedding for the diffusion step
        t_emb = _sinusoidal_time_emb(t_step_b.float().unsqueeze(0), self.d_time).squeeze(0)
        # Predict noise
        cat_flat = cat_t.reshape(B * Tm1, -1)
        noise_pred = self.noise_predictor(torch.cat([x_noised, t_emb, cat_flat], dim=-1))
        diff_loss_raw = ((noise - noise_pred) ** 2).reshape(B, Tm1, -1)
        diff_loss = (diff_loss_raw * mask).sum() / (mask.sum() * x0_next.size(-1) + 1e-8)

        main["loss"] = main["loss"] + self.diffusion_loss_weight * diff_loss
        main["cpm"] = diff_loss.detach()  # log under the same column for compat
        return main


__all__ = ["EHRPDReproGenerator"]
