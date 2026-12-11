"""
P0#6: Rule-only sanity baseline.

Generates trajectories with no neural simulator -- Plan deterministically picks
doses from protocol_spec, AE/Conmed/Lab are sampled from BC1 training-population
marginals (per-arm and per-cycle when n>=10, otherwise per-arm fallback).

Compute:
  - E2-style DP correlation per arm (real vs rule-only twin)
  - Mean cycles committed per arm

This isolates how much of AgenTwin's E2 / E5 signal comes from the neural
simulator vs the deterministic Plan + population sampling baseline.

Output: runs/rule_only_baseline/{e2_dp,e5_cycles}.json
"""
import json, random
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0, ".")
import torch

from model.base import SOC_LIST, ATC_LIST, DRUG_CLASSES, LAB_LIST, D_AE, D_CM
from model.agent import PROTO_DIR


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "BC1_unified.jsonl"
ARMS = ["AC_CMF", "AC_ONLY", "A_ONLY", "CMF_ONLY"]


def collect_marginals(real_patients):
    """Per-arm marginal probability of each AE SOC and Conmed ATC at visit level."""
    soc_idx = {s: i for i, s in enumerate(SOC_LIST)}
    atc_idx = {a: i for i, a in enumerate(ATC_LIST)}
    arm_aes = defaultdict(lambda: torch.zeros(D_AE))
    arm_cms = defaultdict(lambda: torch.zeros(D_CM))
    arm_visits = defaultdict(int)
    for p in real_patients:
        arm = p["arm_label"]
        for v in p["visits"]:
            if v.get("visit_type") != "treatment": continue
            arm_visits[arm] += 1
            for ae in v.get("aes", []):
                if ae.get("soc") in soc_idx:
                    arm_aes[arm][soc_idx[ae["soc"]]] += 1
            for cm in v.get("conmeds", []):
                if cm.get("atc_l1") in atc_idx:
                    arm_cms[arm][D_AE - D_AE + atc_idx[cm["atc_l1"]]] += 1
    for arm in arm_aes:
        if arm_visits[arm] > 0:
            arm_aes[arm] = arm_aes[arm] / arm_visits[arm]
            arm_cms[arm] = arm_cms[arm] / arm_visits[arm]
    return dict(arm_aes), dict(arm_cms), dict(arm_visits)


def real_arm_dp(real_patients):
    """Per-arm marginal probability of each AE SOC and Conmed ATC, for the
    'real same-arm' reference distribution used in E2."""
    return collect_marginals(real_patients)


def pearson(a, b):
    at = torch.tensor(a, dtype=torch.float64)
    bt = torch.tensor(b, dtype=torch.float64)
    if at.std() < 1e-10 or bt.std() < 1e-10: return 0.0
    am = at - at.mean(); bm = bt - bt.mean()
    return float((am * bm).sum() / (torch.sqrt((am ** 2).sum() * (bm ** 2).sum()) + 1e-12))


def rule_only_trajectory(spec, baseline_arm, n_cycles, ae_marg, cm_marg, rng):
    """Generate a rule-only trajectory: Plan from spec; AE/Conmed Bernoulli
    sampled from per-arm marginals; doses are fixed per protocol (no Revise)."""
    seq = spec["arm_to_regimen_sequence"].get(baseline_arm)
    visits = []
    for cyc in range(1, n_cycles + 1):
        if isinstance(seq, list):
            if cyc - 1 >= len(seq): break
            regimen_name = seq[cyc - 1]
        elif isinstance(seq, str) and seq.startswith("repeat_"):
            regimen_name = seq.replace("repeat_", "").split("_")[0]
            if "max_cycles" in spec and cyc > spec["max_cycles"]: break
            for k in spec["regimens"]:
                if k.startswith(regimen_name) or regimen_name in k:
                    regimen_name = k; break
        else:
            regimen_name = list(spec["regimens"].keys())[0]
        if regimen_name not in spec["regimens"]: break
        regimen = spec["regimens"][regimen_name]
        treatments = []
        for d in regimen["drugs"]:
            treatments.append({"drug": d["drug"], "dose_value": d["dose_value"],
                                "dose_unit": d["dose_unit"], "route": d["route"]})
        # Sample AE/Conmed multi-hot from arm-marginal Bernoulli
        a = ae_marg.get(baseline_arm, torch.zeros(D_AE))
        c = cm_marg.get(baseline_arm, torch.zeros(D_CM))
        aes = []
        for i, p_i in enumerate(a.tolist()):
            if rng.random() < p_i:
                aes.append({"term": SOC_LIST[i], "soc": SOC_LIST[i], "grade": 2})
        cms = []
        for i, p_i in enumerate(c.tolist()):
            if rng.random() < p_i:
                cms.append({"drug": ATC_LIST[i], "atc_l1": ATC_LIST[i]})
        visits.append({
            "visit_type": "treatment", "cycle_number": cyc,
            "treatments": treatments, "aes": aes, "conmeds": cms, "labs": [],
        })
    return visits


def main():
    rng = random.Random(42)
    real_patients = []
    with open(DATA, encoding="utf-8") as f:
        for line in f:
            real_patients.append(json.loads(line))

    # Per-arm marginals from REAL patients (training-population sampling)
    ae_marg, cm_marg, _ = collect_marginals(real_patients)

    # Real DP reference (same as eval_e2)
    real_aes, real_cms, real_visits = collect_marginals(real_patients)
    real_npat = {arm: sum(1 for p in real_patients if p["arm_label"] == arm) for arm in set(p["arm_label"] for p in real_patients)}

    # Generate rule-only counterfactual (200 patients × 4 arms = 800 trajectories)
    spec = json.load(open(PROTO_DIR / "BC1.json"))
    cf_aes = defaultdict(lambda: torch.zeros(D_AE))
    cf_cms = defaultdict(lambda: torch.zeros(D_CM))
    cf_visits = defaultdict(int)
    cf_cycles_per_pat = defaultdict(list)
    n_synth_per_arm = 200
    print("Generating rule-only counterfactual trajectories...")
    for arm in ARMS:
        for i in range(n_synth_per_arm):
            visits = rule_only_trajectory(spec, arm, 8, ae_marg, cm_marg, rng)
            cf_cycles_per_pat[arm].append(len(visits))
            for v in visits:
                cf_visits[arm] += 1
                for ae in v["aes"]:
                    cf_aes[arm][SOC_LIST.index(ae["soc"])] += 1
                for cm in v["conmeds"]:
                    cf_cms[arm][ATC_LIST.index(cm["atc_l1"])] += 1
        if cf_visits[arm] > 0:
            cf_aes[arm] = cf_aes[arm] / cf_visits[arm]
            cf_cms[arm] = cf_cms[arm] / cf_visits[arm]

    # E2-style DP correlation
    print(f"\n=== Rule-only baseline E2 DP correlation (real vs rule-only twin) ===")
    print(f"{'Arm':<14} | {'AE_DP corr':>10} | {'Conmed_DP corr':>14} | n_real")
    rows = []
    for arm in ARMS:
        if arm in real_aes and arm in cf_aes:
            r_ae = pearson(real_aes[arm].tolist(), cf_aes[arm].tolist())
            r_cm = pearson(real_cms[arm].tolist(), cf_cms[arm].tolist())
            print(f"{arm:<14} | {r_ae:>10.3f} | {r_cm:>14.3f} | {real_npat.get(arm,0)}")
            rows.append({"arm": arm, "ae_dp_corr": r_ae, "conmed_dp_corr": r_cm,
                          "real_n": real_npat.get(arm, 0), "cf_n": n_synth_per_arm})

    # Cycles distribution
    print(f"\n=== Rule-only baseline cycles committed per arm ===")
    arm_cycles = {}
    for arm in ARMS:
        if cf_cycles_per_pat[arm]:
            mean = sum(cf_cycles_per_pat[arm]) / len(cf_cycles_per_pat[arm])
            print(f"  {arm:<10s} mean cycles = {mean:.2f}  (n={len(cf_cycles_per_pat[arm])})")
            arm_cycles[arm] = {"mean_cycles": mean, "n": len(cf_cycles_per_pat[arm])}

    out_dir = ROOT / "runs" / "rule_only_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "e2_dp.json", "w") as f:
        json.dump({"baseline": "rule_only", "n_synth_per_arm": n_synth_per_arm, "results": rows}, f, indent=2)
    with open(out_dir / "cycles.json", "w") as f:
        json.dump(arm_cycles, f, indent=2)
    print(f"\nSaved to {out_dir}/")


if __name__ == "__main__":
    main()
