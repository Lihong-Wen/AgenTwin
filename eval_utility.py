"""
Utility assessment: severe outcome (DFS event in BC1) prediction AUROC
when training on real vs synthetic / counterfactual twins.

Following TWIN paper §3.6 setup.

Pipeline:
  1. Build patient-level features (max-pooled visit features) + DFS label.
  2. Train logistic regression on REAL train split.
  3. Evaluate on:
     - REAL test split (upper bound)
     - Counterfactual twins of test patients (our method)

If counterfactual twins preserve clinically relevant signal, the classifier
trained on real should achieve similar AUROC on twins.

Output: runs/{ckpt}/utility_eval/utility.json
"""
import argparse, json
from pathlib import Path
import sys
sys.path.insert(0, ".")
import torch

from model import build_model
from model.agent import PlanSimulateCheckReviseAgent
from model.counterfactual import swap_arm_and_run
from model.base import D_AE, D_CM, D_TX, SOC_LIST, ATC_LIST


def visit_features(visit):
    """Multi-hot AE + Conmed + treatment (= 24+15+9 = 48 dim)."""
    soc_idx = {s: i for i, s in enumerate(SOC_LIST)}
    atc_idx = {a: i for i, a in enumerate(ATC_LIST)}
    v = torch.zeros(D_AE + D_CM + D_TX)
    for ae in visit.get("aes", []):
        if ae.get("soc") in soc_idx:
            v[soc_idx[ae["soc"]]] = 1.0
    for cm in visit.get("conmeds", []):
        if cm.get("atc_l1") in atc_idx:
            v[D_AE + atc_idx[cm["atc_l1"]]] = 1.0
    return v


def patient_features(patient_visits):
    """Max-pool over visits."""
    if not patient_visits:
        return torch.zeros(D_AE + D_CM + D_TX)
    return torch.stack([visit_features(v) for v in patient_visits]).max(dim=0).values


def auroc(y_true: torch.Tensor, y_score: torch.Tensor) -> float:
    """Compute AUROC manually (avoid sklearn for portability)."""
    y_true = y_true.float()
    y_score = y_score.float()
    pos = (y_true == 1)
    neg = (y_true == 0)
    n_pos = int(pos.sum()); n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    pos_scores = y_score[pos]; neg_scores = y_score[neg]
    # Compare each pos to each neg
    diff = pos_scores.unsqueeze(1) - neg_scores.unsqueeze(0)
    return float(((diff > 0).float() + 0.5 * (diff == 0).float()).mean())


def train_logreg(X: torch.Tensor, y: torch.Tensor, n_epochs: int = 200, lr: float = 0.1) -> torch.nn.Linear:
    """Simple logistic regression in torch."""
    D = X.size(1)
    model = torch.nn.Linear(D, 1)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    bce = torch.nn.BCEWithLogitsLoss()
    for _ in range(n_epochs):
        opt.zero_grad()
        pred = model(X).squeeze(-1)
        loss = bce(pred, y.float())
        loss.backward(); opt.step()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n_test_synth", type=int, default=100,
                    help="Number of test patients to generate counterfactual twins for")
    args = ap.parse_args()

    # Load splits
    split = json.load(open("data/splits/BC1_seed42.json"))
    train_ids = set(split["train"]); test_ids = set(split["test"])

    # Load real BC1 patients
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
            y.append(int(p["outcomes"].get("dfs_event", False)))
        return torch.stack(X), torch.tensor(y, dtype=torch.long)

    X_tr, y_tr = make_xy(train_ids)
    X_te, y_te = make_xy(test_ids)
    print(f"Train: {len(y_tr)}  ({y_tr.sum().item()} positive)")
    print(f"Test:  {len(y_te)}  ({y_te.sum().item()} positive)")

    # Train logreg on REAL
    print("\nTraining logistic regression on REAL train split...")
    clf = train_logreg(X_tr, y_tr)

    # Evaluate on REAL test
    with torch.no_grad():
        s_te = clf(X_te).squeeze(-1)
    auroc_real = auroc(y_te, s_te)
    print(f"  AUROC on REAL test: {auroc_real:.4f}")

    # Generate counterfactual twins for test patients
    print(f"\nLoading model + generating twins for {args.n_test_synth} test patients...")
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
    agent = PlanSimulateCheckReviseAgent(m, device=args.device, max_iters=3)

    test_patients = [real[i] for i in list(test_ids)[:args.n_test_synth] if i in real]
    X_synth = []; y_synth = []
    for i, p in enumerate(test_patients):
        log, state = swap_arm_and_run(agent, p, new_arm=p["arm_label"], n_cycles=8)
        synth_visits = [v for v in state.visits_so_far if v.get("visit_type") == "treatment"]
        X_synth.append(patient_features(synth_visits))
        y_synth.append(int(p["outcomes"].get("dfs_event", False)))
        if (i + 1) % 20 == 0:
            print(f"  generated {i+1}/{len(test_patients)}")
    X_synth = torch.stack(X_synth)
    y_synth = torch.tensor(y_synth, dtype=torch.long)

    with torch.no_grad():
        s_synth = clf(X_synth).squeeze(-1)
    auroc_synth = auroc(y_synth, s_synth)
    print(f"\n  AUROC on COUNTERFACTUAL TWINS: {auroc_synth:.4f}")
    print(f"  Gap: {auroc_real - auroc_synth:+.4f} (closer to 0 = twins preserve signal)")

    out_dir = Path(args.ckpt).parent / "utility_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "utility.json", "w") as f:
        json.dump({
            "n_train": len(y_tr), "n_test_real": len(y_te), "n_test_synth": len(y_synth),
            "auroc_real_test": auroc_real,
            "auroc_synth_twins": auroc_synth,
            "gap": auroc_real - auroc_synth,
        }, f, indent=2)
    print(f"\nSaved to {out_dir}/")


if __name__ == "__main__":
    main()
