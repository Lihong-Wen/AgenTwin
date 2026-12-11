"""
BaseGenerator abstract class + VisitSequenceDataset.

All generator models subclass BaseGenerator. The training loop (train_base.py)
and evaluation utilities work against this interface. The unified per-visit
representation encoded here (SOC / ATC / treatment / lab fields) is defined in
the Methodology section of the paper ("Problem Setup and Unified
Representation"); the concrete schema dimensions are listed in the appendix of the extended version
("Unified Schema Dimensions").
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
import json, math
from typing import Any
import torch
import torch.nn as nn
from torch.utils.data import Dataset
import pandas as pd


# =============================================================================
# Vocabulary
# =============================================================================
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
UNI_DIR = Path(__file__).resolve().parent.parent / "data_unification" / "outputs"

SOC_LIST = sorted(set(pd.read_csv(UNI_DIR / "ae_to_soc.csv")["soc"].dropna().unique()))
ATC_LIST = sorted(set(pd.read_csv(UNI_DIR / "conmed_to_atc.csv")["atc_l1"].dropna().unique()))
TREAT_VOCAB = json.load(open(UNI_DIR / "treatment_vocab.json"))
DRUG_CLASSES = TREAT_VOCAB["drug_class_vocab"]
DRUG_TO_CLASS = {d: m["drug_class"] for d, m in TREAT_VOCAB["drugs"].items()}
LAB_LIST = ["HGB", "PLT", "ANC", "WBC", "AST", "ALT", "ALK", "BILI", "CREAT"]

D_AE = len(SOC_LIST)            # 24
D_CM = len(ATC_LIST)            # 15 (14 main ATC L1 + OTH)
D_TX = len(DRUG_CLASSES)        # 9
D_LAB = len(LAB_LIST)           # 9
D_LAB_GRADE = 5                 # CTCAE 0-4
D_DT = 1
# Per-visit feature vector layout:
#   ae | cm | tx | lab_val | lab_grade_flat | lab_mask | dt
D_VISIT = D_AE + D_CM + D_TX + D_LAB + D_LAB * D_LAB_GRADE + D_LAB + D_DT

SOC_IDX = {s: i for i, s in enumerate(SOC_LIST)}
ATC_IDX = {a: i for i, a in enumerate(ATC_LIST)}
DC_IDX = {c: i for i, c in enumerate(DRUG_CLASSES)}
LAB_IDX = {l: i for i, l in enumerate(LAB_LIST)}


# =============================================================================
# Per-visit encoding
# =============================================================================
def encode_visit(visit: dict) -> dict:
    """Visit dict -> dict of fixed-shape tensors (per single visit, no batch)."""
    ae = torch.zeros(D_AE)
    ae_grade = torch.zeros(D_AE, dtype=torch.long)  # 0=absent, else per-SOC max grade in 1..4
    for x in visit["aes"]:
        if x["soc"] in SOC_IDX:
            j = SOC_IDX[x["soc"]]
            ae[j] = 1.0
            g = x.get("grade")
            gi = int(g) if isinstance(g, (int, float)) else 2  # None -> 2 (median)
            gi = max(1, min(4, gi))                            # clamp present grade to 1..4
            if gi > int(ae_grade[j]):
                ae_grade[j] = gi
    cm = torch.zeros(D_CM)
    for x in visit["conmeds"]:
        if x["atc_l1"] in ATC_IDX:
            cm[ATC_IDX[x["atc_l1"]]] = 1.0
    tx = torch.zeros(D_TX)
    for t in visit["treatments"]:
        cl = DRUG_TO_CLASS.get(t["drug"])
        if cl in DC_IDX:
            tx[DC_IDX[cl]] = 1.0
    lab_val = torch.zeros(D_LAB)
    lab_grade = torch.zeros(D_LAB, D_LAB_GRADE)  # one-hot grade per lab
    lab_mask = torch.zeros(D_LAB)
    for la in visit.get("labs", []):
        if la["test"] in LAB_IDX:
            i = LAB_IDX[la["test"]]
            if la.get("value") is not None:
                # log1p-normalize lab values (raw range up to ~500; log1p keeps under 7).
                # Prevents huge activations causing NaN losses.
                v = float(la["value"])
                lab_val[i] = math.log1p(abs(v)) * (1.0 if v >= 0 else -1.0)
                lab_mask[i] = 1.0
            g = la.get("ctcae_grade")
            if g is not None and 0 <= g <= 4:
                lab_grade[i, int(g)] = 1.0
    dt = float(visit.get("delta_days_from_prev", 0))
    dt_log = math.log1p(abs(dt)) * (1.0 if dt >= 0 else -1.0)
    return {
        "ae": ae, "ae_grade": ae_grade, "cm": cm, "tx": tx,
        "lab_val": lab_val, "lab_grade": lab_grade, "lab_mask": lab_mask,
        "dt": torch.tensor([dt_log]),
    }


def encode_baseline(p: dict) -> torch.Tensor:
    """Patient-level baseline -> fixed-dim tensor."""
    bl = p.get("baseline", {})
    age = float(bl.get("age", 0)) / 100.0
    sex_f = 1.0 if bl.get("sex") == "F" else 0.0
    sex_m = 1.0 if bl.get("sex") == "M" else 0.0
    ecog = bl.get("ecog")
    ecog_oh = [0.0] * 5
    if ecog is not None and 0 <= int(ecog) <= 4:
        ecog_oh[int(ecog)] = 1.0
    her2_pos = 1.0 if bl.get("her2") == "pos" else 0.0
    her2_neg = 1.0 if bl.get("her2") == "neg" else 0.0
    er_pos = 1.0 if bl.get("er") == "pos" else 0.0
    pr_pos = 1.0 if bl.get("pr") == "pos" else 0.0
    nodes_pos = float(bl.get("nodes_positive", 0)) / 30.0
    bone_mets = 1.0 if bl.get("bone_metastases") else 0.0
    prior_bev = 1.0 if bl.get("prior_bevacizumab") else 0.0
    return torch.tensor([
        age, sex_f, sex_m,
        *ecog_oh,
        her2_pos, her2_neg, er_pos, pr_pos,
        nodes_pos, bone_mets, prior_bev,
    ], dtype=torch.float32)


D_BASELINE = 15  # age + sex(2) + ecog(5) + her2(2) + er + pr + nodes + bone_mets + prior_bev


# =============================================================================
# Dataset: VisitSequence
# =============================================================================
class VisitSequenceDataset(Dataset):
    """
    1 sample = 1 patient, with all visits as a sequence (truncated to max_len).
    For next-visit prediction: at each position t, target = visit[t+1].
    """
    def __init__(self, trials, split="train", seed=1, max_len: int = 50):
        self.max_len = max_len
        self.samples = []
        split_dir = DATA_DIR / "splits"
        for tl in trials:
            seed_use = 42 if (tl == "BC1" and seed == 42) else seed
            split_data = json.load(open(split_dir / f"{tl}_seed{seed_use}.json"))
            allowed = set(split_data[split])
            with open(DATA_DIR / f"{tl}_unified.jsonl") as f:
                for line in f:
                    p = json.loads(line)
                    if p["patient_id"] not in allowed:
                        continue
                    if len(p["visits"]) < 2:
                        continue  # need at least 2 visits to form a next-step pair
                    self.samples.append({"trial": tl, "patient": p})

    def __len__(self): return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        s = self.samples[i]
        p = s["patient"]
        visits = p["visits"][: self.max_len]
        T = len(visits)
        encoded = [encode_visit(v) for v in visits]
        out = {
            "trial": s["trial"],
            "patient_id": p["patient_id"],
            "T": T,
            "ae": torch.stack([e["ae"] for e in encoded]),
            "ae_grade": torch.stack([e["ae_grade"] for e in encoded]),
            "cm": torch.stack([e["cm"] for e in encoded]),
            "tx": torch.stack([e["tx"] for e in encoded]),
            "lab_val": torch.stack([e["lab_val"] for e in encoded]),
            "lab_grade": torch.stack([e["lab_grade"] for e in encoded]),
            "lab_mask": torch.stack([e["lab_mask"] for e in encoded]),
            "dt": torch.stack([e["dt"] for e in encoded]),
            "baseline": encode_baseline(p),
        }
        return out


def collate_visit_seq(batch: list[dict]) -> dict:
    """Pad variable-length sequences to max T in batch."""
    B = len(batch)
    Ts = [b["T"] for b in batch]
    Tmax = max(Ts)

    def pad_2d(key, dim_last):
        out = torch.zeros(B, Tmax, dim_last)
        for i, b in enumerate(batch):
            out[i, :b["T"]] = b[key]
        return out

    def pad_3d(key, d1, d2):
        out = torch.zeros(B, Tmax, d1, d2)
        for i, b in enumerate(batch):
            out[i, :b["T"]] = b[key]
        return out

    mask = torch.zeros(B, Tmax)
    for i, t in enumerate(Ts):
        mask[i, :t] = 1.0

    return {
        "ae":        pad_2d("ae", D_AE),
        "ae_grade":  pad_2d("ae_grade", D_AE),  # float pad; cast to long in loss
        "cm":        pad_2d("cm", D_CM),
        "tx":        pad_2d("tx", D_TX),
        "lab_val":   pad_2d("lab_val", D_LAB),
        "lab_grade": pad_3d("lab_grade", D_LAB, D_LAB_GRADE),
        "lab_mask":  pad_2d("lab_mask", D_LAB),
        "dt":        pad_2d("dt", D_DT),
        "baseline":  torch.stack([b["baseline"] for b in batch]),
        "mask":      mask,
        "trial":     [b["trial"] for b in batch],
        "patient_id":[b["patient_id"] for b in batch],
        "T":         torch.tensor(Ts),
    }


# =============================================================================
# BaseGenerator abstract
# =============================================================================
class BaseGenerator(nn.Module, ABC):
    """Common interface all generator models subclass; see the Methodology
    section of the paper ("Problem Setup and Unified Representation")."""

    @abstractmethod
    def encode_history(self, batch: dict) -> torch.Tensor:
        """Returns latent: [B, T, D_latent]"""

    @abstractmethod
    def predict_next(self, latent: torch.Tensor) -> dict:
        """Returns dict of logits/predictions, shapes match input modalities."""

    def forward(self, batch: dict) -> dict:
        latent = self.encode_history(batch)
        return self.predict_next(latent)

    def loss(self, batch: dict, predictions: dict) -> dict:
        """Standard next-step loss: predict visit[t+1] from latent at position t.
        Subclasses can override to add CPM or other auxiliary losses."""
        mask = batch["mask"][:, 1:]  # next-visit mask (last position has no next)
        # Shift targets
        ae_tgt   = batch["ae"][:, 1:]
        cm_tgt   = batch["cm"][:, 1:]
        tx_tgt   = batch["tx"][:, 1:]
        lab_g    = batch["lab_grade"][:, 1:]
        lab_m    = batch["lab_mask"][:, 1:]
        dt_tgt   = batch["dt"][:, 1:]

        # Predictions are aligned with current step; we predict next-step from current latent
        ae_logits = predictions["ae_logits"][:, :-1]
        cm_logits = predictions["cm_logits"][:, :-1]
        tx_logits = predictions["tx_logits"][:, :-1]
        lab_logits = predictions["lab_grade_logits"][:, :-1]  # [B, T-1, 9, 5]
        dt_pred = predictions["dt_pred"][:, :-1]

        bce = nn.functional.binary_cross_entropy_with_logits
        m = mask.unsqueeze(-1).float()
        ae_loss = (bce(ae_logits, ae_tgt, reduction="none") * m).sum() / (m.sum() * D_AE + 1e-8)
        cm_loss = (bce(cm_logits, cm_tgt, reduction="none") * m).sum() / (m.sum() * D_CM + 1e-8)
        tx_loss = (bce(tx_logits, tx_tgt, reduction="none") * m).sum() / (m.sum() * D_TX + 1e-8)

        # AE grade (optional, additive): per-SOC ordinal grade CE, only where the AE
        # is present in the target. Keeps the binary presence loss above untouched.
        ce = nn.functional.cross_entropy
        ae_grade_loss = torch.zeros((), device=ae_loss.device)
        if "ae_grade_logits" in predictions and "ae_grade" in batch:
            ag_logits = predictions["ae_grade_logits"][:, :-1]        # [B, T-1, D_AE, 4]
            ag_tgt = batch["ae_grade"][:, 1:].long()                  # [B, T-1, D_AE] in 0..4
            cls = (ag_tgt - 1).clamp(0, 3)                            # grade 1..4 -> class 0..3
            ag_raw = ce(ag_logits.reshape(-1, 4), cls.reshape(-1), reduction="none").reshape(ag_tgt.shape)
            present = (ag_tgt > 0).float() * m.squeeze(-1).unsqueeze(-1)  # present AND not padding
            ae_grade_loss = (ag_raw * present).sum() / (present.sum() + 1e-8)

        # Lab grade: cross-entropy per lab, only where lab_mask=1 (lab measured)
        lab_g_idx = lab_g.argmax(dim=-1)  # [B, T-1, 9]
        lab_loss_raw = ce(lab_logits.reshape(-1, D_LAB_GRADE),
                           lab_g_idx.reshape(-1), reduction="none").reshape(*lab_g_idx.shape)
        lab_m_eff = (m.squeeze(-1).unsqueeze(-1).expand(-1, -1, D_LAB)) * lab_m
        lab_loss = (lab_loss_raw * lab_m_eff).sum() / (lab_m_eff.sum() + 1e-8)

        dt_loss = (((dt_pred - dt_tgt) ** 2) * m).sum() / (m.sum() + 1e-8)

        # Default weights (can be overridden by subclasses)
        w = self.loss_weights
        total = (w["ae"] * ae_loss + w["conmed"] * cm_loss + w["tx"] * tx_loss
                 + w["lab"] * lab_loss + w["dt"] * dt_loss
                 + w.get("ae_grade", 0.5) * ae_grade_loss)

        return {
            "loss": total,
            "ae": ae_loss.detach(), "conmed": cm_loss.detach(),
            "tx": tx_loss.detach(), "lab": lab_loss.detach(), "dt": dt_loss.detach(),
            "ae_grade": ae_grade_loss.detach(),
        }

    @torch.no_grad()
    def sample(self, batch: dict, n_steps: int = 1, *, mode: str = "stochastic",
               threshold: float = 0.15, return_probs: bool = False, **kwargs) -> dict:
        """Sample next visit modalities.

        mode="stochastic": Bernoulli sample for AE/Conmed/Tx, multinomial for lab grade.
        mode="threshold":  binary threshold at `threshold` (default 0.15, lower than 0.5
                           to compensate sparse multi-hot bias toward all-zero).

        return_probs=True: also include the raw sigmoid/softmax probabilities under
            keys ae_prob, cm_prob, tx_prob, lab_grade_prob. The agent's Check stage
            uses these to apply confidence-gated rules (B4 in §5.6.3) — noise stays
            in the trajectory output (Bernoulli sample) but does not enter control.
        """
        preds = self.forward(batch)
        ae_p = torch.sigmoid(preds["ae_logits"])
        cm_p = torch.sigmoid(preds["cm_logits"])
        tx_p = torch.sigmoid(preds["tx_logits"])
        lab_p = torch.softmax(preds["lab_grade_logits"], dim=-1)
        if mode == "stochastic":
            ae = torch.bernoulli(ae_p)
            cm = torch.bernoulli(cm_p)
            tx = torch.bernoulli(tx_p)
            B, T, L, G = lab_p.shape
            lab = torch.multinomial(lab_p.reshape(-1, G), 1).reshape(B, T, L)
        else:
            ae = (ae_p > threshold).float()
            cm = (cm_p > threshold).float()
            tx = (tx_p > threshold).float()
            lab = preds["lab_grade_logits"].argmax(dim=-1)
        out = {"ae": ae, "cm": cm, "tx": tx, "lab_grade": lab, "dt": preds["dt_pred"]}
        if "ae_grade_logits" in preds:
            # emitted grade = argmax over {g1..g4} + 1 (only meaningful where AE present)
            out["ae_grade"] = preds["ae_grade_logits"].argmax(dim=-1) + 1   # [B,T,D_AE] in 1..4
            out["ae_grade_prob"] = torch.softmax(preds["ae_grade_logits"], dim=-1)
        if return_probs:
            out["ae_prob"] = ae_p
            out["cm_prob"] = cm_p
            out["tx_prob"] = tx_p
            out["lab_grade_prob"] = lab_p
        return out

    @property
    def loss_weights(self) -> dict:
        # dt weight is very low: targets are log1p(days) and MSE is unbounded;
        # we don't want it to dominate gradient direction during smoke training.
        return {"ae": 1.0, "conmed": 1.0, "tx": 0.5, "lab": 0.5, "dt": 0.001}


__all__ = [
    "BaseGenerator", "VisitSequenceDataset", "collate_visit_seq",
    "encode_visit", "encode_baseline",
    "D_AE", "D_CM", "D_TX", "D_LAB", "D_LAB_GRADE", "D_DT", "D_VISIT", "D_BASELINE",
    "SOC_LIST", "ATC_LIST", "DRUG_CLASSES", "LAB_LIST",
]
