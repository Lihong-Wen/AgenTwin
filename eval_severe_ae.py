"""Severe-AE (grade>=3) evaluation for the exp-2 grade-head checkpoint.
Per BC1 arm, compares the twin's severe-AE per-SOC marginal to real:
  - EXPECTED severe marginal: mean over visits of P(present)*P(grade>=3|present)
  - SAMPLED severe marginal:  from the sampled trajectory grades
against the real grade>=3 per-SOC rate. Also reports the overall severe fraction
(twin vs real) — the headline H1 capability number (was 0.000 before the head).
Metric suite (Spearman/cosine/JSD/top-k/Pearson) reused from eval_e2_metrics.
"""
import argparse, json
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0, ".")
import numpy as np
import torch

from model.agent import PlanSimulateCheckReviseAgent
from model.counterfactual import swap_arm_and_run
from eval_e2_metrics import load_ckpt, suite

ARMS = ["AC_CMF", "AC_ONLY", "A_ONLY", "CMF_ONLY"]
DATA = Path("data/BC1_unified.jsonl")


def _is_severe(g):
    return isinstance(g, (int, float)) and int(g) >= 3


def real_severe():
    from model.base import SOC_LIST
    si = {s: i for i, s in enumerate(SOC_LIST)}
    sev = defaultdict(lambda: np.zeros(len(SOC_LIST)))
    nv = defaultdict(int); n_sev = defaultdict(int); n_ae = defaultdict(int)
    for line in open(DATA, encoding="utf-8"):
        p = json.loads(line); arm = p["arm_label"]
        for v in p["visits"]:
            nv[arm] += 1
            for ae in v["aes"]:
                if ae["soc"] in si:
                    n_ae[arm] += 1
                    if _is_severe(ae.get("grade")):
                        sev[arm][si[ae["soc"]]] += 1; n_sev[arm] += 1
    for arm in sev:
        if nv[arm]: sev[arm] /= nv[arm]
    return dict(sev), dict(n_sev), dict(n_ae)


def twin_severe(model, n_patients, device):
    from model.base import SOC_LIST
    si = {s: i for i, s in enumerate(SOC_LIST)}
    nS = len(SOC_LIST)
    exp_sev = defaultdict(lambda: np.zeros(nS))   # expected P(present)*P(g>=3)
    samp_sev = defaultdict(lambda: np.zeros(nS))  # sampled grade>=3 rate
    nvis = defaultdict(int); n_sev = defaultdict(int); n_ae = defaultdict(int)
    ag = PlanSimulateCheckReviseAgent(model, device=device, max_iters=3, check_mode="stochastic")
    pats = [json.loads(l) for i, l in enumerate(open(DATA, encoding="utf-8")) if i < n_patients]
    for pi, p in enumerate(pats):
        for arm in ARMS:
            _, st = swap_arm_and_run(ag, p, new_arm=arm, n_cycles=8)
            for v in st.visits_so_far:
                if v.get("visit_type") != "treatment": continue
                nvis[arm] += 1
                ap = v.get("ae_prob"); gp = v.get("ae_grade_prob")
                if ap is not None and gp is not None:
                    ap = np.array(ap); gp = np.array(gp)  # [24], [24,4]
                    exp_sev[arm] += ap * gp[:, 2:].sum(axis=1)   # classes 2,3 = grade 3,4
                for ae in v.get("aes", []):
                    if ae.get("soc") in si:
                        n_ae[arm] += 1
                        if _is_severe(ae.get("grade")):
                            samp_sev[arm][si[ae["soc"]]] += 1; n_sev[arm] += 1
        if (pi + 1) % 20 == 0: print(f"  {pi+1}/{len(pats)}", flush=True)
    for arm in list(nvis):
        if nvis[arm]: exp_sev[arm] /= nvis[arm]; samp_sev[arm] /= nvis[arm]
    return dict(exp_sev), dict(samp_sev), dict(n_sev), dict(n_ae)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n_patients", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out_subdir", default="severe_ae")
    args = ap.parse_args()

    model, cfg = load_ckpt(args.ckpt, args.device)
    print("real severe marginals..."); r_sev, r_nsev, r_nae = real_severe()
    print(f"twin on {args.n_patients} x 4 arms...")
    e_sev, s_sev, t_nsev, t_nae = twin_severe(model, args.n_patients, args.device)

    out = {"n_patients": args.n_patients, "arms": {}}
    print(f"\n{'arm':<10}{'real sev%':>10}{'twin sev%(samp)':>16}{'  | severe-SOC marginal metrics (expected vs real)'}")
    for arm in ARMS:
        if arm not in r_sev or arm not in e_sev: continue
        real_frac = r_nsev.get(arm, 0) / max(r_nae.get(arm, 0), 1)
        twin_frac = t_nsev.get(arm, 0) / max(t_nae.get(arm, 0), 1)
        m_exp = suite(e_sev[arm], r_sev[arm])
        m_samp = suite(s_sev[arm], r_sev[arm])
        out["arms"][arm] = {
            "real_severe_frac": real_frac, "twin_severe_frac": twin_frac,
            "metrics_expected": m_exp, "metrics_sampled": m_samp,
            "real_sev_marg": r_sev[arm].tolist(),
            "exp_sev_marg": e_sev[arm].tolist(), "samp_sev_marg": s_sev[arm].tolist(),
        }
        print(f"{arm:<10}{real_frac:>10.3f}{twin_frac:>16.3f}   "
              f"spear={m_exp['spearman']:.3f} cos={m_exp['cosine']:.3f} "
              f"top5={m_exp['top5_overlap']:.2f} jsd={m_exp['jsd_dist']:.3f}")

    od = Path(args.ckpt).parent / args.out_subdir
    od.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(od / "severe_ae.json", "w"), indent=2)
    print(f"\nSaved {od}/severe_ae.json")


if __name__ == "__main__":
    main()
