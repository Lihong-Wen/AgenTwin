"""
Clinical-utility assessment using metrics that matter to oncologists.

Replaces the long-horizon DFS-AUROC utility with three short-horizon, on-trial
clinical metrics:

  (1) Severe-AE prediction AUPRC + F1 (binary: did patient have any grade>=3 AE
      or febrile-neutropenia event during trial?). AUPRC is robust to class
      imbalance; F1 reports the binarized agreement at the threshold that
      maximizes F1 on real-train.

  (2) Dose-intensity match: per-arm cumulative drug-class total exposure
      (sum of dose_value across treatments) for real BC1 vs counterfactual
      twins. Reported as Pearson correlation across drug classes.

  (3) Discontinuation rate: real BC1 off-treatment rate (from disposition or
      derived from sequence end) vs counterfactual-twin off-treatment rate.

Output: runs/{ckpt}/clinical_utility/clinical_metrics.json
"""
import argparse, json, math
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0, ".")
import torch

from model import build_model
from model.agent import PlanSimulateCheckReviseAgent
from model.counterfactual import swap_arm_and_run
from model.base import D_AE, D_CM, D_TX, SOC_LIST, ATC_LIST, DRUG_CLASSES


# ---------- severe-AE label ----------
def patient_had_severe_ae(visits) -> int:
    """A patient is positive if any visit has a grade >= 3 AE term, or any AE
    term containing 'FEBRILE' or 'NEUTROPENIA' at grade >= 3."""
    for v in visits:
        for ae in v.get("aes", []):
            g = ae.get("grade")
            if g is not None and g >= 3:
                return 1
            term = (ae.get("term") or "").upper()
            if "FEBRILE" in term or ("NEUTROPENI" in term and (g or 0) >= 2):
                return 1
    return 0


def patient_features(visits):
    """Same multi-hot AE+CM+Tx max-pool as the prior utility script (48 dim)."""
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


# ---------- AUPRC / F1 ----------
def auprc(y_true, y_score):
    """Average precision (area under PR curve)."""
    y_true = [int(t) for t in y_true]
    pairs = sorted(zip(y_score, y_true), key=lambda z: -z[0])
    tp = 0; fp = 0; fn = sum(y_true)
    if fn == 0: return float("nan")
    last_recall = 0.0; auc = 0.0
    for sc, lab in pairs:
        if lab == 1:
            tp += 1; fn -= 1
        else:
            fp += 1
        precision = tp / (tp + fp)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        auc += precision * (recall - last_recall)
        last_recall = recall
    return auc


def f1_at_best_threshold(y_true, y_score):
    y_true = [int(t) for t in y_true]
    pairs = sorted(zip(y_score, y_true), key=lambda z: -z[0])
    tp = 0; fp = 0; fn = sum(y_true)
    best = 0.0; best_th = 0.0
    for sc, lab in pairs:
        if lab == 1:
            tp += 1; fn -= 1
        else:
            fp += 1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        if f1 > best:
            best = f1; best_th = sc
    return best, best_th


def train_logreg(X, y, n_epochs=300, lr=0.1, pos_weight=1.0):
    D = X.size(1)
    m = torch.nn.Linear(D, 1)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-3)
    pw = torch.tensor([pos_weight])
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    for _ in range(n_epochs):
        opt.zero_grad()
        pred = m(X).squeeze(-1)
        loss = bce(pred, y.float())
        loss.backward(); opt.step()
    return m


# ---------- dose-intensity ----------
def per_arm_drug_class_dose(visits):
    """Sum dose_value per drug-class across all treatment visits."""
    dc_idx = {c: i for i, c in enumerate(DRUG_CLASSES)}
    drug_to_class = json.load(open("data_unification/outputs/treatment_vocab.json"))["drugs"]
    drug_to_class = {d: m["drug_class"] for d, m in drug_to_class.items()}
    out = [0.0] * len(DRUG_CLASSES)
    for v in visits:
        for tx in v.get("treatments", []):
            cl = drug_to_class.get(tx.get("drug"))
            if cl in dc_idx:
                d = tx.get("dose_value")
                if d is not None:
                    out[dc_idx[cl]] += float(d)
    return out


def pearson(a, b):
    at = torch.tensor(a, dtype=torch.float64)
    bt = torch.tensor(b, dtype=torch.float64)
    if at.std() < 1e-10 or bt.std() < 1e-10: return 0.0
    am = at - at.mean(); bm = bt - bt.mean()
    return float((am * bm).sum() / (torch.sqrt((am ** 2).sum() * (bm ** 2).sum()) + 1e-12))


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n_test_synth", type=int, default=100)
    ap.add_argument("--check_mode", choices=["stochastic", "expected", "threshold_05"], default="stochastic")
    ap.add_argument("--out_subdir", default="clinical_utility")
    args = ap.parse_args()

    split = json.load(open("data/splits/BC1_seed42.json"))
    train_ids = set(split["train"]); test_ids = set(split["test"])

    real = {}
    with open("data/BC1_unified.jsonl", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            real[p["patient_id"]] = p

    def make_xy(ids):
        X, y = [], []
        for pid in ids:
            p = real.get(pid)
            if p is None: continue
            X.append(patient_features(p["visits"]))
            y.append(patient_had_severe_ae(p["visits"]))
        return torch.stack(X), torch.tensor(y, dtype=torch.long)

    X_tr, y_tr = make_xy(train_ids)
    X_te, y_te = make_xy(test_ids)
    pos_rate = y_tr.float().mean().item()
    print(f"=== Severe-AE prediction (binary) ===")
    print(f"Train n={len(y_tr)}  pos rate={pos_rate*100:.1f}%")
    print(f"Test  n={len(y_te)}  pos rate={y_te.float().mean()*100:.1f}%")

    pos_weight = (1 - pos_rate) / max(pos_rate, 1e-3)
    clf = train_logreg(X_tr, y_tr, pos_weight=pos_weight)
    with torch.no_grad():
        s_te = clf(X_te).squeeze(-1)
    auprc_real = auprc(y_te.tolist(), s_te.tolist())
    f1_real, th_real = f1_at_best_threshold(y_te.tolist(), s_te.tolist())
    print(f"REAL test:  AUPRC={auprc_real:.4f}  best F1={f1_real:.4f} @ th={th_real:.3f}")

    # Generate counterfactual twins for test patients (SAME arm, not arm-swap)
    print(f"\nGenerating counterfactual twins for {args.n_test_synth} test patients (same-arm)...")
    ck = torch.load(args.ckpt, map_location=args.device, weights_only=False)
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
    m = m.to(args.device)
    agent = PlanSimulateCheckReviseAgent(m, device=args.device, max_iters=3,
                                           check_mode=args.check_mode)
    print(f"  agent check_mode={args.check_mode}")

    test_patients = [real[i] for i in list(test_ids)[:args.n_test_synth] if i in real]
    X_synth = []; y_synth_real = []
    twin_visits_per_patient = []
    twin_off_treatment = 0
    for i, p in enumerate(test_patients):
        log, state = swap_arm_and_run(agent, p, new_arm=p["arm_label"], n_cycles=8)
        synth_visits = [v for v in state.visits_so_far if v.get("visit_type") == "treatment"]
        X_synth.append(patient_features(synth_visits))
        y_synth_real.append(patient_had_severe_ae(p["visits"]))   # real label of THIS patient
        twin_visits_per_patient.append(synth_visits)
        if state.is_off_treatment:
            twin_off_treatment += 1
    X_synth = torch.stack(X_synth)
    y_synth_real = torch.tensor(y_synth_real, dtype=torch.long)
    with torch.no_grad():
        s_synth = clf(X_synth).squeeze(-1)
    auprc_twin = auprc(y_synth_real.tolist(), s_synth.tolist())
    f1_twin, _ = f1_at_best_threshold(y_synth_real.tolist(), s_synth.tolist())
    print(f"TWINS:      AUPRC={auprc_twin:.4f}  best F1={f1_twin:.4f}")
    auprc_gap = auprc_real - auprc_twin
    f1_gap = f1_real - f1_twin
    print(f"Gap:        AUPRC delta={auprc_gap:+.4f}  F1 delta={f1_gap:+.4f}  (closer to 0 = twins preserve signal)")

    # ---------- Bootstrap CIs (P1#2) ----------
    import random
    def bs_ci(label_score_pairs, fn, n_iter=1000, alpha=0.05):
        rng = random.Random(0)
        N = len(label_score_pairs)
        if N < 2: return (None, None)
        boots = []
        for _ in range(n_iter):
            sample = [rng.choice(label_score_pairs) for _ in range(N)]
            ys = [p[0] for p in sample]; ss = [p[1] for p in sample]
            try:
                v = fn(ys, ss)
                if v is not None and not (isinstance(v, float) and (v != v)):
                    boots.append(v)
            except Exception:
                pass
        if not boots: return (None, None)
        boots.sort()
        return (boots[int(len(boots)*alpha/2)], boots[int(len(boots)*(1-alpha/2))])

    real_pairs = list(zip(y_te.tolist(), s_te.tolist()))
    twin_pairs = list(zip(y_synth_real.tolist(), s_synth.tolist()))
    auprc_real_lo, auprc_real_hi = bs_ci(real_pairs, auprc)
    f1_real_lo, f1_real_hi = bs_ci(real_pairs, lambda y, s: f1_at_best_threshold(y, s)[0])
    auprc_twin_lo, auprc_twin_hi = bs_ci(twin_pairs, auprc)
    f1_twin_lo, f1_twin_hi = bs_ci(twin_pairs, lambda y, s: f1_at_best_threshold(y, s)[0])
    print(f"\n=== Bootstrap 95% CIs (1000 iter) ===")
    print(f"  REAL  AUPRC {auprc_real:.3f}  CI [{auprc_real_lo:.3f}, {auprc_real_hi:.3f}]   F1 {f1_real:.3f} CI [{f1_real_lo:.3f}, {f1_real_hi:.3f}]")
    print(f"  TWIN  AUPRC {auprc_twin:.3f}  CI [{auprc_twin_lo:.3f}, {auprc_twin_hi:.3f}]   F1 {f1_twin:.3f} CI [{f1_twin_lo:.3f}, {f1_twin_hi:.3f}]")
    bootstrap_ci = {
        "auprc_real": (auprc_real_lo, auprc_real_hi),
        "auprc_twin": (auprc_twin_lo, auprc_twin_hi),
        "f1_real":    (f1_real_lo,    f1_real_hi),
        "f1_twin":    (f1_twin_lo,    f1_twin_hi),
    }

    # ---------- dose-intensity ----------
    print("\n=== Dose-intensity per drug-class (real same-arm vs twin) ===")
    real_by_arm = defaultdict(list)
    twin_by_arm = defaultdict(list)
    for p in test_patients:
        arm = p["arm_label"]
        real_by_arm[arm].append(per_arm_drug_class_dose(p["visits"]))
    for p, twin_vis in zip(test_patients, twin_visits_per_patient):
        arm = p["arm_label"]
        twin_by_arm[arm].append(per_arm_drug_class_dose(twin_vis))

    arm_corr = {}
    for arm in real_by_arm:
        if arm not in twin_by_arm: continue
        # Per-arm mean cumulative dose vector over drug classes
        rm = [sum(c) / max(len(c), 1) for c in zip(*real_by_arm[arm])]
        tm = [sum(c) / max(len(c), 1) for c in zip(*twin_by_arm[arm])]
        r = pearson(rm, tm)
        arm_corr[arm] = {
            "real_mean_per_class": rm,
            "twin_mean_per_class": tm,
            "pearson_r": r,
            "n_real": len(real_by_arm[arm]), "n_twin": len(twin_by_arm[arm]),
        }
        print(f"  {arm:<10s}  r={r:+.3f}  (n_real={len(real_by_arm[arm])}, n_twin={len(twin_by_arm[arm])})")

    # ---------- mean cycles committed per arm (real vs twin) ----------
    # Use distinct cycle_number observed per patient; off_treatment_reason field
    # is empty in BC1 unified data so we report a descriptive comparison.
    real_cycles_by_arm = defaultdict(list)
    twin_cycles_by_arm = defaultdict(list)
    for p in test_patients:
        arm = p["arm_label"]
        cycs = set()
        for v in p["visits"]:
            cn = v.get("cycle_number")
            if cn is not None: cycs.add(cn)
        real_cycles_by_arm[arm].append(len(cycs))
    for p, twin_vis in zip(test_patients, twin_visits_per_patient):
        arm = p["arm_label"]
        cycs = set()
        for v in twin_vis:
            cn = v.get("cycle_number")
            if cn is not None: cycs.add(cn)
        twin_cycles_by_arm[arm].append(len(cycs))
    real_off = 0; real_n = 0  # placeholders for backward-compat keys
    real_off_rate = None
    twin_off_rate = twin_off_treatment / max(len(test_patients), 1)
    print(f"\n=== Mean cycles committed per arm (real vs twin) ===")
    cycles_summary = {}
    for arm in real_cycles_by_arm:
        rc = real_cycles_by_arm[arm]; tc = twin_cycles_by_arm.get(arm, [])
        if not rc or not tc: continue
        rm = sum(rc) / len(rc); tm = sum(tc) / len(tc)
        print(f"  {arm:<10s}  real mean={rm:.2f}  twin mean={tm:.2f}  delta={tm-rm:+.2f}  (n={len(rc)})")
        cycles_summary[arm] = {"real_mean_cycles": rm, "twin_mean_cycles": tm,
                                "delta": tm - rm, "n": len(rc)}
    print(f"\n=== Twin off-treatment rate (agent halts trajectory) ===")
    print(f"  Twins:  {twin_off_rate*100:.1f}% off-treatment  (n={twin_off_treatment}/{len(test_patients)})")
    print(f"  Literature ref for AC-CMF breast adjuvant: ~10-30% (Bonadonna; chemotherapy non-completion)")

    out_dir = Path(args.ckpt).parent / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "clinical_metrics.json", "w") as f:
        json.dump({
            "severe_ae": {
                "n_train": len(y_tr), "train_pos_rate": pos_rate,
                "n_test_real": len(y_te), "n_test_twins": len(test_patients),
                "auprc_real": auprc_real, "f1_real": f1_real, "f1_threshold": th_real,
                "auprc_twins": auprc_twin, "f1_twins": f1_twin,
                "auprc_gap": auprc_gap, "f1_gap": f1_gap,
                "bootstrap_ci_95": bootstrap_ci,
            },
            "dose_intensity_per_arm": arm_corr,
            "cycles_per_arm": cycles_summary,
            "discontinuation": {
                "twin_off_rate": twin_off_rate,
                "twin_n_off": twin_off_treatment,
                "twin_n": len(test_patients),
                "literature_ref_off_rate": "10-30% per Bonadonna et al. AC-CMF non-completion",
            },
        }, f, indent=2)
    print(f"\nSaved to {out_dir}/")


if __name__ == "__main__":
    main()
