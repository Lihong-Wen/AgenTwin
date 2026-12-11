"""
E2 Counterfactual fidelity evaluation (BC1 only).

For each BC1 patient (or sample of patients):
  - Run agent.run_loop under each of the 4 arms (counterfactual swap).
  - Aggregate per-arm distributions of: AE/SOC, Conmed/ATC, lab grades.

Compare counterfactual distributions to REAL same-arm patient distributions:
  - Pearson DP (dimension-wise probability) correlation per modality
  - Severe outcome (DFS event) AUROC: train LSTM on real BC1, predict on counterfactual twins

Output: runs/{ckpt}/e2_eval/
  - per_patient_arm_summary.json
  - dp_correlation.json
  - auroc.json (if severe outcome head trained)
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


def load_ckpt(path: str, device: str):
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
    bad = [k for k in missing if not k.startswith("head_ae_grade")]
    assert not bad and not unexpected, f"ckpt mismatch missing={bad} unexpected={unexpected}"
    m.eval()
    return m, cfg


def collect_real_arm_distributions():
    """For each BC1 arm, compute mean per-SOC AE rate and per-ATC Conmed rate
    across that arm's patients."""
    from model.base import SOC_LIST, ATC_LIST
    arm_aes = defaultdict(lambda: np.zeros(len(SOC_LIST), dtype=np.float64))
    arm_cms = defaultdict(lambda: np.zeros(len(ATC_LIST), dtype=np.float64))
    arm_visits = defaultdict(int)
    arm_patients = defaultdict(int)
    soc_idx = {s: i for i, s in enumerate(SOC_LIST)}
    atc_idx = {a: i for i, a in enumerate(ATC_LIST)}
    for line in open(DATA, encoding="utf-8"):
        p = json.loads(line)
        arm = p["arm_label"]
        arm_patients[arm] += 1
        for v in p["visits"]:
            arm_visits[arm] += 1
            for ae in v["aes"]:
                if ae["soc"] in soc_idx:
                    arm_aes[arm][soc_idx[ae["soc"]]] += 1.0
            for cm in v["conmeds"]:
                if cm["atc_l1"] in atc_idx:
                    arm_cms[arm][atc_idx[cm["atc_l1"]]] += 1.0
    # Normalize to per-visit rate
    for arm in arm_aes:
        if arm_visits[arm] > 0:
            arm_aes[arm] /= arm_visits[arm]
            arm_cms[arm] /= arm_visits[arm]
    return dict(arm_aes), dict(arm_cms), dict(arm_patients), dict(arm_visits)


def collect_counterfactual_distributions(model, n_patients: int, device: str,
                                            check_mode: str = "stochastic"):
    """Run agent on `n_patients` BC1 patients × 4 arms; aggregate per-arm distributions
    of generated AE/Conmed rates."""
    from model.base import SOC_LIST, ATC_LIST
    soc_idx = {s: i for i, s in enumerate(SOC_LIST)}
    atc_idx = {a: i for i, a in enumerate(ATC_LIST)}
    arm_aes = defaultdict(lambda: np.zeros(len(SOC_LIST), dtype=np.float64))
    arm_cms = defaultdict(lambda: np.zeros(len(ATC_LIST), dtype=np.float64))
    arm_visit_count = defaultdict(int)
    arm_patient_count = defaultdict(int)

    agent = PlanSimulateCheckReviseAgent(model, device=device, max_iters=3,
                                           check_mode=check_mode)
    patients = []
    with open(DATA, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_patients: break
            patients.append(json.loads(line))

    for p_idx, p in enumerate(patients):
        for arm in ARMS:
            log, state = swap_arm_and_run(agent, p, new_arm=arm, n_cycles=8)
            arm_patient_count[arm] += 1
            for v in state.visits_so_far:
                if v.get("visit_type") == "treatment":
                    arm_visit_count[arm] += 1
                    for ae in v.get("aes", []):
                        if ae.get("soc") in soc_idx:
                            arm_aes[arm][soc_idx[ae["soc"]]] += 1.0
                    for cm in v.get("conmeds", []):
                        if cm.get("atc_l1") in atc_idx:
                            arm_cms[arm][atc_idx[cm["atc_l1"]]] += 1.0
        if (p_idx + 1) % 10 == 0:
            print(f"  processed {p_idx+1}/{len(patients)} patients")
    for arm in arm_aes:
        if arm_visit_count[arm] > 0:
            arm_aes[arm] /= arm_visit_count[arm]
            arm_cms[arm] /= arm_visit_count[arm]
    return dict(arm_aes), dict(arm_cms), dict(arm_patient_count), dict(arm_visit_count)


def pearson_corr(a, b):
    """Use torch (numpy.corrcoef BLAS silently crashes in this env)."""
    at = torch.tensor(a, dtype=torch.float64)
    bt = torch.tensor(b, dtype=torch.float64)
    if at.std() < 1e-10 or bt.std() < 1e-10:
        return 0.0
    am = at - at.mean()
    bm = bt - bt.mean()
    return float((am * bm).sum() / (torch.sqrt((am ** 2).sum() * (bm ** 2).sum()) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n_patients", type=int, default=50)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--check_mode", choices=["stochastic", "expected", "threshold_05"], default="stochastic")
    ap.add_argument("--out_subdir", default="e2_eval")
    args = ap.parse_args()

    print(f"Loading {args.ckpt}...")
    model, cfg = load_ckpt(args.ckpt, args.device)
    model = model.to(args.device)

    print(f"\n[1/2] Real arm distributions...")
    real_aes, real_cms, real_npat, real_nvis = collect_real_arm_distributions()
    print(f"  real arms: {dict(real_npat)}")

    print(f"\n[2/2] Counterfactual on {args.n_patients} patients x 4 arms (check_mode={args.check_mode})...")
    cf_aes, cf_cms, cf_npat, cf_nvis = collect_counterfactual_distributions(
        model, args.n_patients, args.device, check_mode=args.check_mode)
    print(f"  cf arm visits: {dict(cf_nvis)}")

    # Pearson DP correlations (per-arm AE; per-arm Conmed)
    print(f"\n=== Pearson DP correlations (counterfactual vs real same-arm) ===")
    rows = []
    print(f"{'Arm':<14} | {'AE_DP corr':>10} | {'Conmed_DP corr':>14}")
    for arm in ARMS:
        if arm in real_aes and arm in cf_aes:
            r_ae = pearson_corr(real_aes[arm], cf_aes[arm])
            r_cm = pearson_corr(real_cms[arm], cf_cms[arm])
            print(f"{arm:<14} | {r_ae:>10.3f} | {r_cm:>14.3f}")
            rows.append({"arm": arm, "ae_dp_corr": r_ae, "conmed_dp_corr": r_cm,
                          "real_n": real_npat.get(arm, 0), "cf_n": cf_npat.get(arm, 0)})
        else:
            print(f"{arm:<14} | {'--':>10} | {'--':>14}")
            rows.append({"arm": arm, "ae_dp_corr": None, "conmed_dp_corr": None,
                          "real_n": real_npat.get(arm, 0), "cf_n": cf_npat.get(arm, 0)})

    out_dir = Path(args.ckpt).parent / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "dp_correlation.json", "w") as f:
        json.dump({"n_patients": args.n_patients, "results": rows}, f, indent=2)
    print(f"\nSaved to {out_dir}/")


if __name__ == "__main__":
    main()
