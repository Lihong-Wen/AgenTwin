"""
ProtocolEncoder — encodes each trial's protocol fact sheet into a fixed-dim
embedding vector that conditions the generator.

Structured encoder: TF-IDF + SVD compression of the protocol fact sheet.
  - Deterministic, zero external download, ~1k params, fully reproducible.
  - Bag-of-words, no medical semantics. The paper compares this structured
    encoder against a Bio_ClinicalBERT embedding (see the "Protocol Encoder:
    Structured vs. Bio_ClinicalBERT" ablation).

Design:
  - Cache 4 trial embeddings to data_unification/outputs/protocol_embeddings.json
  - At training/inference, look up by trial label (constant during a run)
  - Tiny trainable projection: cached_dim -> d_model
"""
import json, re
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

try:
    from .base import D_BASELINE, DRUG_CLASSES, DRUG_TO_CLASS  # noqa: F401
except ImportError:
    DRUG_CLASSES = ["alkylating", "anthracenedione", "anthracycline", "antimetabolite",
                    "corticosteroid", "placebo", "rescue_modulator", "taxane",
                    "topoisomerase_I_inhibitor"]
    DRUG_TO_CLASS = {}  # populated lazily below if needed

PROTOCOL_DIR = Path(__file__).resolve().parent.parent / "data_unification" / "protocol_summaries"
CACHE_PATH = (
    Path(__file__).resolve().parent.parent / "data_unification" / "outputs" / "protocol_embeddings.json"
)

TRIAL_FILES = {
    "BC1":      "BC1_BIG2-98_protocol_summary.txt",
    "BC2":      "BC2_BCIRG005_protocol_summary.txt",
    "COLO":     "COLO_VELOUR_protocol_summary.txt",
    "PROSTATE": "PROSTATE_TROPIC_protocol_summary.txt",
}


# =============================================================================
# 1. Fact sheet extraction
# =============================================================================
def extract_fact_sheet(text: str) -> str:
    """Extract the FACT SHEET / AGENT-CONDITIONING FACT SHEET section.

    BC1 calls it 'LLM-READY FACT SHEET' (section 21).
    Others call it 'AGENT-CONDITIONING FACT SHEET' (section 9).
    Both end with 'End of LLM-ready protocol summary.' or 'How to feed this'.
    """
    pat = re.compile(r"(LLM-READY FACT SHEET|AGENT-CONDITIONING FACT SHEET)", re.IGNORECASE)
    m = pat.search(text)
    if not m:
        return text  # fallback to whole document
    rest = text[m.start():]
    # Cut at next major section boundary (look for ====== HOW TO FEED ...) or End-of-summary
    end_pat = re.compile(r"(HOW TO FEED THIS INTO|End of LLM-ready)", re.IGNORECASE)
    em = end_pat.search(rest)
    if em:
        rest = rest[: em.start()]
    return rest


# =============================================================================
# 2. TF-IDF + SVD pipeline (deterministic; cached to disk)
# =============================================================================
def _tokenize(text: str) -> list[str]:
    """Simple word tokenizer. Lower-case, alphanumeric tokens only."""
    return re.findall(r"[A-Za-z][A-Za-z0-9_]+", text.lower())


def _build_tfidf(docs: list[str], min_df: int = 1) -> tuple[np.ndarray, list[str]]:
    """Returns (TFIDF matrix [N, V], vocab)."""
    from collections import Counter
    df = Counter()
    tokenized = [_tokenize(d) for d in docs]
    for toks in tokenized:
        for w in set(toks):
            df[w] += 1
    vocab = sorted([w for w, c in df.items() if c >= min_df])
    vidx = {w: i for i, w in enumerate(vocab)}
    N = len(docs)
    V = len(vocab)
    mat = np.zeros((N, V), dtype=np.float64)
    for i, toks in enumerate(tokenized):
        tc = Counter(toks)
        if not tc:
            continue
        denom = sum(tc.values())
        for w, c in tc.items():
            if w in vidx:
                tf = c / denom
                idf = np.log((N + 1) / (df[w] + 1)) + 1.0
                mat[i, vidx[w]] = tf * idf
    return mat, vocab


def build_protocol_embeddings(d_out: int = 64) -> dict:
    """Build TF-IDF + SVD embeddings for the 4 trials. Saves to CACHE_PATH."""
    docs = []
    trials = []
    for tl, fn in TRIAL_FILES.items():
        text = (PROTOCOL_DIR / fn).read_text(encoding="utf-8")
        docs.append(extract_fact_sheet(text))
        trials.append(tl)

    mat, vocab = _build_tfidf(docs, min_df=1)
    # SVD compress to d_out (use torch SVD; np.linalg.svd has BLAS issue in this env)
    mat_t = torch.from_numpy(mat).float()
    u, s, _ = torch.linalg.svd(mat_t, full_matrices=False)
    rank = min(d_out, mat.shape[0])
    emb = (u[:, :rank] * s[:rank]).numpy()
    if emb.shape[1] < d_out:
        emb = np.pad(emb, ((0, 0), (0, d_out - emb.shape[1])))

    out = {
        "version": "v1_tfidf_svd",
        "d_out": d_out,
        "vocab_size": len(vocab),
        "trials": trials,
        "embeddings": {tl: emb[i].tolist() for i, tl in enumerate(trials)},
    }
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def load_protocol_embeddings(d_out: int = 64) -> dict:
    """Load cached embeddings; build if missing or wrong dim."""
    if CACHE_PATH.exists():
        cache = json.load(open(CACHE_PATH))
        if cache.get("d_out") == d_out and set(cache.get("trials", [])) == set(TRIAL_FILES.keys()):
            return cache
    return build_protocol_embeddings(d_out=d_out)


# =============================================================================
# 3. ProtocolEncoder module
# =============================================================================
class ProtocolEncoder(nn.Module):
    """Lookup table -> small projection MLP.

    Behavior:
      - During training/inference, batch["trial"] is a list of trial labels per sample.
      - We look up the cached fixed-dim embedding for each sample's trial.
      - A small trainable projection maps it to d_model.
    """
    def __init__(self, d_model: int = 128, d_emb: int = 64, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_emb = d_emb
        cache = load_protocol_embeddings(d_out=d_emb)
        # Stack into [n_trials, d_emb] tensor + label-to-row map
        trials = sorted(TRIAL_FILES.keys())
        emb = torch.tensor(
            [cache["embeddings"][tl] for tl in trials], dtype=torch.float32
        )
        self.register_buffer("embeddings", emb)             # [n_trials, d_emb]
        self.trial_to_idx = {tl: i for i, tl in enumerate(trials)}

        self.proj = nn.Sequential(
            nn.Linear(d_emb, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, trial_labels: list[str]) -> torch.Tensor:
        """trial_labels: list of length B -> [B, d_model] tensor."""
        idx = torch.tensor(
            [self.trial_to_idx[t] for t in trial_labels],
            dtype=torch.long, device=self.embeddings.device,
        )
        emb = self.embeddings[idx]            # [B, d_emb]
        return self.proj(emb)                 # [B, d_model]


# =============================================================================
# 4. Structured protocol encoder (hand-crafted features from protocol_spec JSON)
# =============================================================================
PROTO_SPEC_DIR = Path(__file__).resolve().parent.parent / "protocol_spec"

# Hard-coded trial metadata (orthogonal to TF-IDF; explicit clinical knowledge)
TRIAL_CLINICAL_META = {
    "BC1":      {"cancer": "breast",     "setting": "adjuvant"},
    "BC2":      {"cancer": "breast",     "setting": "adjuvant"},
    "COLO":     {"cancer": "colorectal", "setting": "metastatic_2L"},
    "PROSTATE": {"cancer": "prostate",   "setting": "metastatic_post_docetaxel"},
}
CANCER_TYPES = ["breast", "colorectal", "prostate"]
SETTINGS = ["adjuvant", "metastatic_2L", "metastatic_post_docetaxel"]


def _load_drug_to_class():
    """Lazy-load DRUG_TO_CLASS from treatment_vocab.json if not imported."""
    global DRUG_TO_CLASS
    if DRUG_TO_CLASS:
        return DRUG_TO_CLASS
    tv_path = Path(__file__).resolve().parent.parent / "data_unification" / "outputs" / "treatment_vocab.json"
    tv = json.load(open(tv_path))
    DRUG_TO_CLASS = {d: m["drug_class"] for d, m in tv["drugs"].items()}
    return DRUG_TO_CLASS


def build_structured_features(trial: str) -> np.ndarray:
    """Build a fixed-length feature vector from protocol_spec/{trial}.json
    + hard-coded clinical metadata.
    Layout (20 dims):
      [0:3]   cancer type one-hot (breast / colorectal / prostate)
      [3:6]   setting one-hot
      [6:15]  drug class composition fraction (9 dims, sum=1)
      [15]    mean cycle days / 30 (normalized; 0.4 - 1.4)
      [16]    log1p(max_cycles)/log1p(20) (0..1, =1 if no max)
      [17]    has_max_cycles (binary)
      [18]    n_safety_rules / 15 (normalized)
      [19]    n_off_treatment_triggers / 8
    """
    spec = json.load(open(PROTO_SPEC_DIR / f"{trial}.json"))
    drug_to_class = _load_drug_to_class()

    feat = np.zeros(20, dtype=np.float32)

    # Cancer type one-hot
    meta = TRIAL_CLINICAL_META.get(trial, {})
    if meta.get("cancer") in CANCER_TYPES:
        feat[CANCER_TYPES.index(meta["cancer"])] = 1.0
    # Setting one-hot
    if meta.get("setting") in SETTINGS:
        feat[3 + SETTINGS.index(meta["setting"])] = 1.0

    # Drug class composition (across all regimens)
    drug_class_counts = np.zeros(len(DRUG_CLASSES), dtype=np.float32)
    n_drugs_total = 0
    for reg_name, reg in spec["regimens"].items():
        for drug_def in reg["drugs"]:
            cl = drug_to_class.get(drug_def["drug"])
            if cl in DRUG_CLASSES:
                drug_class_counts[DRUG_CLASSES.index(cl)] += 1
                n_drugs_total += 1
    if n_drugs_total > 0:
        feat[6:6 + len(DRUG_CLASSES)] = drug_class_counts / n_drugs_total

    # Mean cycle days
    cycle_days_list = [r.get("cycle_days", spec.get("cycle_days_default", 21))
                       for r in spec["regimens"].values()]
    feat[15] = float(np.mean(cycle_days_list)) / 30.0

    # Max cycles
    if "max_cycles" in spec:
        feat[16] = float(np.log1p(spec["max_cycles"])) / float(np.log1p(20))
        feat[17] = 1.0
    else:
        feat[16] = 1.0; feat[17] = 0.0

    # N safety rules / triggers
    feat[18] = len(spec.get("safety_thresholds", [])) / 15.0
    feat[19] = len(spec.get("off_treatment_triggers", [])) / 8.0

    return feat


def build_structured_embeddings_cache():
    out = {}
    for tl in TRIAL_FILES:
        out[tl] = build_structured_features(tl).tolist()
    cache_path = CACHE_PATH.parent / "protocol_embeddings_structured.json"
    cache_path.write_text(
        json.dumps({"version": "v1_structured", "d_out": 20, "trials": list(out.keys()),
                    "embeddings": out}, indent=2),
        encoding="utf-8",
    )
    return out, cache_path


class StructuredProtocolEncoder(nn.Module):
    """Hand-crafted features (20 dims) -> small projection MLP."""
    def __init__(self, d_model: int = 128, dropout: float = 0.1):
        super().__init__()
        feats = {tl: build_structured_features(tl) for tl in TRIAL_FILES}
        emb = torch.tensor(np.stack([feats[tl] for tl in sorted(TRIAL_FILES.keys())],
                                     axis=0), dtype=torch.float32)
        self.register_buffer("embeddings", emb)        # [4, 20]
        self.trial_to_idx = {tl: i for i, tl in enumerate(sorted(TRIAL_FILES.keys()))}
        self.d_model = d_model
        self.proj = nn.Sequential(
            nn.Linear(20, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, trial_labels: list[str]) -> torch.Tensor:
        idx = torch.tensor([self.trial_to_idx[t] for t in trial_labels],
                            dtype=torch.long, device=self.embeddings.device)
        return self.proj(self.embeddings[idx])


# =============================================================================
# 5. Clinical BERT protocol encoder (Bio_ClinicalBERT mean-pooled embeddings)
# =============================================================================
CLINICAL_BERT_CACHE_PATH = (
    Path(__file__).resolve().parent.parent / "data_unification" / "outputs"
    / "protocol_embeddings_clinical_bert.json"
)
CLINICAL_BERT_MODEL = "emilyalsentzer/Bio_ClinicalBERT"


def build_clinical_bert_embeddings() -> dict:
    """One-shot: encode each trial's fact sheet via Bio_ClinicalBERT mean-pool.
    Cached to disk; only run if cache missing."""
    if CLINICAL_BERT_CACHE_PATH.exists():
        return json.load(open(CLINICAL_BERT_CACHE_PATH))

    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(CLINICAL_BERT_MODEL)
    model = AutoModel.from_pretrained(CLINICAL_BERT_MODEL)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    out = {"version": "v1_clinical_bert", "d_out": 768, "trials": [], "embeddings": {}}
    for tl, fn in TRIAL_FILES.items():
        text = (PROTOCOL_DIR / fn).read_text(encoding="utf-8")
        fact = extract_fact_sheet(text)
        toks = tok(fact, return_tensors="pt", truncation=True, max_length=512, padding=True)
        toks = {k: v.to(device) for k, v in toks.items()}
        with torch.no_grad():
            res = model(**toks)
        mask = toks["attention_mask"].unsqueeze(-1).float()
        pooled = (res.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        out["trials"].append(tl)
        out["embeddings"][tl] = pooled[0].cpu().tolist()
    CLINICAL_BERT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CLINICAL_BERT_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


class ClinicalBertProtocolEncoder(nn.Module):
    """Pre-cached Bio_ClinicalBERT (768-dim) -> projection MLP."""
    def __init__(self, d_model: int = 128, dropout: float = 0.1):
        super().__init__()
        cache = build_clinical_bert_embeddings()
        trials = sorted(TRIAL_FILES.keys())
        emb = torch.tensor([cache["embeddings"][t] for t in trials], dtype=torch.float32)
        self.register_buffer("embeddings", emb)
        self.trial_to_idx = {t: i for i, t in enumerate(trials)}
        self.proj = nn.Sequential(
            nn.Linear(768, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, trial_labels: list[str]) -> torch.Tensor:
        idx = torch.tensor([self.trial_to_idx[t] for t in trial_labels],
                            dtype=torch.long, device=self.embeddings.device)
        return self.proj(self.embeddings[idx])


# =============================================================================
# 6. CLI: build cache (for first run / inspection)
# =============================================================================
if __name__ == "__main__":
    cache = build_protocol_embeddings(d_out=64)
    print(f"Built protocol embeddings:")
    print(f"  vocab size: {cache['vocab_size']}")
    print(f"  d_out: {cache['d_out']}")
    print(f"  trials: {cache['trials']}")
    print(f"  cache: {CACHE_PATH}")
    # Sanity: cosine similarity between trials
    embs = np.array([cache["embeddings"][t] for t in cache["trials"]])
    norm = np.linalg.norm(embs, axis=1, keepdims=True)
    cos = (embs @ embs.T) / (norm @ norm.T + 1e-8)
    print(f"\nCosine similarity matrix (should show BC1/BC2 close, COLO/PROSTATE distinct):")
    print(f"          {' '.join(f'{t:>10}' for t in cache['trials'])}")
    for i, t in enumerate(cache["trials"]):
        print(f"  {t:>8} {' '.join(f'{cos[i,j]:>10.3f}' for j in range(len(cache['trials'])))}")
