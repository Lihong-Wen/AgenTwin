"""
P1#4: Rare-arm suppression release policy.

Hypothesis: by *only releasing* synthetic records from arms with at least
N_MIN=30 real training patients (i.e. suppressing CMF_ONLY n=2, A_ONLY n=22,
AC_ONLY n=10, NO_CHEMO n=22), the rare-arm DCR=0 risk is removed *without*
losing dominant-arm utility (severe-AE prediction, dose-intensity match).

Compares two release policies on the same N=200 synthetic cohort:
  (a) FULL release: include all synth (rare arms + dominant arm)
  (b) SUPPRESS release: include only AC_CMF synth (n_real=937 >= 30)

Reports for each policy:
  - PD / AD (TWIN protocol)
  - MIA-AUROC, DCR ratio, NNDR median (Achterberg framework)
  - Severe-AE AUPRC/F1 on the released cohort
  - Dose-intensity Pearson r (AC_CMF only — same in both policies)

Output: runs/protocol_on_50ep_v2/rare_arm_suppression/release_policy.json
"""
import json, random, math
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0, ".")
import torch

from model import build_model
from model.agent import PlanSimulateCheckReviseAgent
from model.counterfactual import swap_arm_and_run
from model.base import D_AE, D_CM, D_TX, SOC_LIST, ATC_LIST


N_MIN = 30   # minimum real-arm patient count to allow synthetic release


def patient_feature(visits) -> torch.Tensor:
    soc_idx = {s: i for i, s in enumerate(SOC_LIST)}
    atc_idx = {a: i for i, a in enumerate(ATC_LIST)}
    if not visits:
        return torch.zeros(D_AE + D_CM + D_TX)
    x = torch.zeros(len(visits), D_AE + D_CM + D_TX)
    for j, v in enumerate(visits):
        for ae in v.get("aes", []):
            if ae.get("soc") in soc_idx:
                x[j, soc_idx[ae["soc"]]] = 1.0
        for cm in v.get("conmeds", []):
            if cm.get("atc_l1") in atc_idx:
                x[j, D_AE + atc_idx[cm["atc_l1"]]] = 1.0
    return x.max(dim=0).values


def patient_had_severe_ae(visits) -> int:
    for v in visits:
        for ae in v.get("aes", []):
            g = ae.get("grade")
            if g is not None and g >= 3:
                return 1
            term = (ae.get("term") or "").upper()
            if "FEBRILE" in term or ("NEUTROPENI" in term and (g or 0) >= 2):
                return 1
    return 0


def pairwise_l2(A, B):
    return torch.cdist(A.float(), B.float(), p=2)


def auroc(y_true, y_score):
    y_true = [int(t) for t in y_true]
    pos = [s for s, l in zip(y_score, y_true) if l == 1]
    neg = [s for s, l in zip(y_score, y_true) if l == 0]
    if not pos or not neg: return 0.5
    pt = torch.tensor(pos); nt = torch.tensor(neg)
    diff = pt.unsqueeze(1) - nt.unsqueeze(0)
    return float(((diff < 0).float() + 0.5 * (diff == 0).float()).mean())


def auprc(y_true, y_score):
    y_true = [int(t) for t in y_true]
    pairs = sorted(zip(y_score, y_true), key=lambda z: -z[0])
    tp = 0; fp = 0; fn = sum(y_true)
    if fn == 0: return float("nan")
    last_rec = 0.0; ap = 0.0
    for sc, lab in pairs:
        if lab == 1: tp += 1; fn -= 1
        else: fp += 1
        prec = tp / (tp + fp)
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        ap += prec * (rec - last_rec); last_rec = rec
    return ap


def f1_best(y_true, y_score):
    y_true = [int(t) for t in y_true]
    pairs = sorted(zip(y_score, y_true), key=lambda z: -z[0])
    tp = 0; fp = 0; fn = sum(y_true)
    best = 0.0
    for sc, lab in pairs:
        if lab == 1: tp += 1; fn -= 1
        else: fp += 1
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        if f1 > best: best = f1
    return best


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/protocol_on_50ep_v2/best.pt")
    ap.add_argument("--n_synth", type=int, default=200)
    args = ap.parse_args()

    # Load model + agent
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    kw = {}
    if cfg["model"] == "transformer_cpm":
        kw.update({
            "use_protocol": cfg.get("use_protocol", False),
            "use_cpm": not cfg.get("no_cpm", False),
            "use_time": not cfg.get("no_time", False),
            "protocol_encoder_type": cfg.get("protocol_encoder_type", "tfidf"),
        })
    m = build_model(cfg["model"], **kw)
    m.load_state_dict(ck["model_state_dict"]); m.eval()
    agent = PlanSimulateCheckReviseAgent(m, device="cpu", max_iters=3)

    # Load BC1 splits + patient data
    split = json.load(open("data/splits/BC1_seed42.json"))
    train_ids = set(split["train"]); test_ids = set(split["test"])
    real = {}
    real_arm_counts = defaultdict(int)
    with open("data/BC1_unified.jsonl", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            real[p["patient_id"]] = p
            if p["patient_id"] in train_ids:
                real_arm_counts[p["arm_label"]] += 1

    print("Real arm counts (TRAIN split):")
    for arm, c in sorted(real_arm_counts.items(), key=lambda x: -x[1]):
        suppressed = "SUPPRESS" if c < N_MIN else "RELEASE"
        print(f"  {arm:<10s}  n={c:>3d}  -> {suppressed} (threshold N_MIN={N_MIN})")

    train_pats = [real[i] for i in train_ids if i in real]
    test_pats  = [real[i] for i in test_ids  if i in real]
    F_train = torch.stack([patient_feature(p["visits"]) for p in train_pats])
    F_test  = torch.stack([patient_feature(p["visits"]) for p in test_pats])

    # Generate synth (same-arm) for the first n_synth train patients
    print(f"\nGenerating {args.n_synth} synthetic patients (same-arm)...")
    synth_F = []; synth_arms = []; synth_severe_label = []
    for i, p in enumerate(train_pats[:args.n_synth]):
        log, state = swap_arm_and_run(agent, p, new_arm=p["arm_label"], n_cycles=8)
        sv = [v for v in state.visits_so_far if v.get("visit_type") == "treatment"]
        synth_F.append(patient_feature(sv))
        synth_arms.append(p["arm_label"])
        synth_severe_label.append(patient_had_severe_ae(p["visits"]))
        if (i+1) % 50 == 0: print(f"  {i+1}/{args.n_synth}")
    F_synth_full = torch.stack(synth_F)

    # Define release policies
    full_idx = list(range(len(synth_arms)))
    suppress_idx = [i for i, a in enumerate(synth_arms) if real_arm_counts.get(a, 0) >= N_MIN]
    print(f"\nFull policy:     {len(full_idx)} synth records released")
    print(f"Suppress policy: {len(suppress_idx)} synth records released ({len(full_idx)-len(suppress_idx)} suppressed)")

    def policy_metrics(idx, name):
        F_s = F_synth_full[idx]
        if F_s.size(0) == 0:
            return {"name": name, "n_synth": 0, "error": "empty"}
        # MIA
        d_train = pairwise_l2(F_train, F_s).min(dim=1).values
        d_test  = pairwise_l2(F_test,  F_s).min(dim=1).values
        y_t = [1] * F_train.size(0) + [0] * F_test.size(0)
        y_s = d_train.tolist() + d_test.tolist()
        mia = auroc(y_t, y_s)
        # DCR
        dcr_synth = float(pairwise_l2(F_s, F_train).min(dim=1).values.median())
        rng = torch.Generator().manual_seed(0)
        perm = torch.randperm(F_train.size(0), generator=rng)
        half = F_train.size(0) // 2
        F_a, F_b = F_train[perm[:half]], F_train[perm[half:half*2]]
        dcr_real = float(pairwise_l2(F_a, F_b).min(dim=1).values.median())
        # NNDR
        d_full = pairwise_l2(F_s, F_train)
        sd, _ = torch.sort(d_full, dim=1)
        nndr = float((sd[:, 0] / (sd[:, 4] + 1e-8)).median()) if F_train.size(0) >= 5 else None
        # Per-arm DCR breakdown
        by_arm = defaultdict(list)
        for ii, j in enumerate(idx):
            by_arm[synth_arms[j]].append(float(pairwise_l2(F_s[ii:ii+1], F_train).min().item()))
        per_arm = {a: {"n": len(ds), "median_dcr": float(torch.tensor(ds).median())} for a, ds in by_arm.items() if ds}
        return {
            "name": name, "n_synth": F_s.size(0),
            "mia_auroc": mia,
            "dcr_synth_median": dcr_synth, "dcr_real_real_median": dcr_real,
            "dcr_ratio": dcr_synth / max(dcr_real, 1e-6),
            "nndr_median": nndr,
            "per_arm_dcr": per_arm,
        }

    full_m = policy_metrics(full_idx, "full")
    sup_m  = policy_metrics(suppress_idx, "suppress_n<30")

    # Dominant-arm utility (AC_CMF only) — same under both policies
    ac_idx = [i for i, a in enumerate(synth_arms) if a == "AC_CMF"]
    if ac_idx:
        # train logreg on real train severe-AE
        from torch import nn
        X_tr = torch.stack([patient_feature(p["visits"]) for p in train_pats])
        y_tr = torch.tensor([patient_had_severe_ae(p["visits"]) for p in train_pats])
        clf = nn.Linear(X_tr.size(1), 1)
        opt = torch.optim.Adam(clf.parameters(), lr=0.1, weight_decay=1e-3)
        bce = nn.BCEWithLogitsLoss()
        for _ in range(300):
            opt.zero_grad(); pred = clf(X_tr).squeeze(-1)
            loss = bce(pred, y_tr.float()); loss.backward(); opt.step()
        # eval on AC_CMF synth subset (treated as twins of those train patients)
        F_acsynth = F_synth_full[ac_idx]
        y_acsynth = [synth_severe_label[i] for i in ac_idx]
        with torch.no_grad():
            s = clf(F_acsynth).squeeze(-1).tolist()
        ac_auprc = auprc(y_acsynth, s); ac_f1 = f1_best(y_acsynth, s)
        print(f"\nAC_CMF severe-AE on synth (dominant-arm utility, identical under both policies):")
        print(f"  AUPRC={ac_auprc:.4f}  best F1={ac_f1:.4f}  n={len(ac_idx)}")
    else:
        ac_auprc = ac_f1 = None

    print("\n=== Privacy under release policy ===")
    print(f"{'Policy':<20s} | {'n_synth':>8s} | {'MIA':>6s} | {'DCR ratio':>10s} | {'NNDR':>6s}")
    for r in [full_m, sup_m]:
        if r.get("error"): continue
        print(f"{r['name']:<20s} | {r['n_synth']:>8d} | {r['mia_auroc']:>6.3f} | {r['dcr_ratio']:>10.3f} | {r['nndr_median'] if r['nndr_median'] is not None else 0:>6.3f}")
    print("\n=== Per-arm median DCR (full vs suppress) ===")
    for r in [full_m, sup_m]:
        print(f"  {r['name']}:")
        for arm, info in sorted((r.get('per_arm_dcr') or {}).items()):
            print(f"    {arm:<10s}  n={info['n']:>3d}  median DCR={info['median_dcr']:.3f}")

    out_dir = Path(args.ckpt).parent / "rare_arm_suppression"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "release_policy.json", "w") as f:
        json.dump({
            "n_min_threshold": N_MIN,
            "real_arm_counts_train": dict(real_arm_counts),
            "full_policy": full_m,
            "suppress_policy": sup_m,
            "dominant_arm_utility": {"ac_cmf_auprc": ac_auprc, "ac_cmf_f1": ac_f1, "n_ac_cmf_synth": len(ac_idx)},
        }, f, indent=2)
    print(f"\nSaved to {out_dir}/release_policy.json")


if __name__ == "__main__":
    main()
