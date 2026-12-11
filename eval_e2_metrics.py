"""E2 re-measurement (experiment (1)): is the AE counterfactual weakness the
MODEL or the METRIC? For each BC1 patient x 4 arms, accumulate BOTH the
Bernoulli-sampled AE/Conmed marginal (as in eval_e2_counterfactual.py) AND the
model's expected-probability marginal (mean per-visit P), then score each against
the real same-arm marginal under a suite of metrics:
  Pearson, Spearman, uncentered cosine, Jensen-Shannon distance, per-dim MAE,
  top-k overlap.
Probability marginals remove Bernoulli sampling noise; the alternative metrics
test whether Pearson-over-sparse-marginal is just a fragile measure.

Usage: python eval_e2_metrics.py --ckpt runs/protocol_on_50ep_v2/best.pt \
         --n_patients 200 --device cuda --out_subdir e2_metrics_rep1
"""
import argparse, json
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0, ".")
import numpy as np
import torch

from model import build_model
from model.agent import PlanSimulateCheckReviseAgent
from model.counterfactual import swap_arm_and_run

ARMS = ["AC_CMF", "AC_ONLY", "A_ONLY", "CMF_ONLY"]
DATA = Path("data/BC1_unified.jsonl")


def load_ckpt(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    kw = {}
    if cfg["model"] == "transformer_cpm":
        kw.update({
            "use_protocol": cfg.get("use_protocol", False),
            "use_cpm": not cfg.get("no_cpm", False),
            "use_time": not cfg.get("no_time", False),
            "react_decoder": cfg.get("react_decoder", "none"),
            "protocol_encoder_type": cfg.get("protocol_encoder_type", "tfidf"),
        })
    m = build_model(cfg["model"], **kw)
    missing, unexpected = m.load_state_dict(ck["model_state_dict"], strict=False)
    # old (no-grade-head) ckpts legitimately miss head_ae_grade.*; any OTHER missing
    # or any unexpected key is a real mismatch.
    bad = [k for k in missing if not k.startswith("head_ae_grade")]
    assert not bad and not unexpected, f"ckpt mismatch missing={bad} unexpected={unexpected}"
    m.eval()
    return m.to(device), cfg


def real_marginals():
    from model.base import SOC_LIST, ATC_LIST
    soc_idx = {s: i for i, s in enumerate(SOC_LIST)}
    atc_idx = {a: i for i, a in enumerate(ATC_LIST)}
    aes = defaultdict(lambda: np.zeros(len(SOC_LIST)))
    cms = defaultdict(lambda: np.zeros(len(ATC_LIST)))
    nv = defaultdict(int)
    for line in open(DATA, encoding="utf-8"):
        p = json.loads(line); arm = p["arm_label"]
        for v in p["visits"]:
            nv[arm] += 1
            for ae in v["aes"]:
                if ae["soc"] in soc_idx: aes[arm][soc_idx[ae["soc"]]] += 1
            for cm in v["conmeds"]:
                if cm["atc_l1"] in atc_idx: cms[arm][atc_idx[cm["atc_l1"]]] += 1
    for arm in aes:
        if nv[arm]: aes[arm] /= nv[arm]; cms[arm] /= nv[arm]
    return dict(aes), dict(cms)


def cf_marginals(model, n_patients, device):
    """Return per-arm sampled AND probability marginals for AE and Conmed."""
    from model.base import SOC_LIST, ATC_LIST
    soc_idx = {s: i for i, s in enumerate(SOC_LIST)}
    atc_idx = {a: i for i, a in enumerate(ATC_LIST)}
    nS, nA = len(SOC_LIST), len(ATC_LIST)
    samp_ae = defaultdict(lambda: np.zeros(nS)); samp_cm = defaultdict(lambda: np.zeros(nA))
    prob_ae = defaultdict(lambda: np.zeros(nS)); prob_cm = defaultdict(lambda: np.zeros(nA))
    nvis = defaultdict(int)
    agent = PlanSimulateCheckReviseAgent(model, device=device, max_iters=3, check_mode="stochastic")
    pats = []
    with open(DATA, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_patients: break
            pats.append(json.loads(line))
    for pi, p in enumerate(pats):
        for arm in ARMS:
            _, state = swap_arm_and_run(agent, p, new_arm=arm, n_cycles=8)
            for v in state.visits_so_far:
                if v.get("visit_type") != "treatment": continue
                nvis[arm] += 1
                for ae in v.get("aes", []):
                    if ae.get("soc") in soc_idx: samp_ae[arm][soc_idx[ae["soc"]]] += 1
                for cm in v.get("conmeds", []):
                    if cm.get("atc_l1") in atc_idx: samp_cm[arm][atc_idx[cm["atc_l1"]]] += 1
                if v.get("ae_prob") is not None: prob_ae[arm] += np.array(v["ae_prob"])
                if v.get("cm_prob") is not None: prob_cm[arm] += np.array(v["cm_prob"])
        if (pi + 1) % 20 == 0: print(f"  {pi+1}/{len(pats)}", flush=True)
    for arm in list(nvis):
        if nvis[arm]:
            samp_ae[arm] /= nvis[arm]; samp_cm[arm] /= nvis[arm]
            prob_ae[arm] /= nvis[arm]; prob_cm[arm] /= nvis[arm]
    return dict(samp_ae), dict(samp_cm), dict(prob_ae), dict(prob_cm)


# ----- metric suite -----
def _t(a): return torch.tensor(np.asarray(a), dtype=torch.float64)

def pearson(a, b):
    a, b = _t(a), _t(b)
    if a.std() < 1e-10 or b.std() < 1e-10: return 0.0
    a = a - a.mean(); b = b - b.mean()
    return float((a*b).sum() / (torch.sqrt((a**2).sum()*(b**2).sum())+1e-12))

def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return pearson(ra, rb)

def cosine(a, b):
    a, b = _t(a), _t(b)
    return float((a*b).sum() / (a.norm()*b.norm()+1e-12))

def jsd(a, b):
    a = np.asarray(a, float).clip(0); b = np.asarray(b, float).clip(0)
    if a.sum() == 0 or b.sum() == 0: return 1.0
    p = a/a.sum(); q = b/b.sum(); m = 0.5*(p+q); eps = 1e-12
    kl = lambda x, y: float(np.sum(x*np.log((x+eps)/(y+eps))))
    return float(np.sqrt(max(0.0, 0.5*kl(p, m)+0.5*kl(q, m)) / np.log(2)))  # JS distance in [0,1]

def mae(a, b): return float(np.mean(np.abs(np.asarray(a)-np.asarray(b))))

def topk_overlap(a, b, k=5):
    ta = set(np.argsort(a)[-k:]); tb = set(np.argsort(b)[-k:])
    return len(ta & tb) / k

def suite(cf, real):
    return {"pearson": pearson(real, cf), "spearman": spearman(real, cf),
            "cosine": cosine(real, cf), "jsd_dist": jsd(real, cf),
            "mae": mae(real, cf), "top5_overlap": topk_overlap(real, cf, 5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n_patients", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out_subdir", default="e2_metrics")
    args = ap.parse_args()

    model, cfg = load_ckpt(args.ckpt, args.device)
    print("real marginals..."); r_ae, r_cm = real_marginals()
    print(f"cf on {args.n_patients} x 4 arms...")
    s_ae, s_cm, p_ae, p_cm = cf_marginals(model, args.n_patients, args.device)

    out = {"n_patients": args.n_patients, "arms": {}}
    print(f"\n{'arm':<10} {'mode':<7} {'pears':>6} {'spear':>6} {'cos':>6} {'jsd':>6} {'mae':>6} {'top5':>5}")
    for arm in ARMS:
        if arm not in r_ae or arm not in s_ae: continue
        rec = {
            "ae_sampled": suite(s_ae[arm], r_ae[arm]),
            "ae_prob":    suite(p_ae[arm], r_ae[arm]),
            "conmed_sampled": suite(s_cm[arm], r_cm[arm]),
            "conmed_prob":    suite(p_cm[arm], r_cm[arm]),
            "real_ae": r_ae[arm].tolist(), "samp_ae": s_ae[arm].tolist(), "prob_ae": p_ae[arm].tolist(),
            "real_cm": r_cm[arm].tolist(), "samp_cm": s_cm[arm].tolist(), "prob_cm": p_cm[arm].tolist(),
        }
        out["arms"][arm] = rec
        for tag in ["ae_sampled", "ae_prob"]:
            m = rec[tag]
            print(f"{arm:<10} {tag.split('_')[1]:<7} {m['pearson']:>6.3f} {m['spearman']:>6.3f} "
                  f"{m['cosine']:>6.3f} {m['jsd_dist']:>6.3f} {m['mae']:>6.3f} {m['top5_overlap']:>5.2f}")

    od = Path(args.ckpt).parent / args.out_subdir
    od.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(od / "e2_metrics.json", "w"), indent=2)
    print(f"\nSaved {od}/e2_metrics.json")


if __name__ == "__main__":
    main()
