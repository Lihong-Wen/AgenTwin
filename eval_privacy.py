"""
Privacy assessment of synthetic / counterfactual twins.

Follows TWIN paper (KDD'23) §3.7:
  (1) Presence Disclosure (PD): given m% of training records as known,
      sensitivity = #(known visits matched in synthetic) / #known.
  (2) Attribute Disclosure (AD): given partial features (x%) of training
      records, infer remaining features via kNN over synthetic; mean sensitivity.

We compare against KNN baseline (which essentially copies real visits) — TWIN
showed lower sensitivity = better privacy.

Output: runs/{ckpt}/privacy_eval/privacy.json
"""
import argparse, json, random
from pathlib import Path
import sys
sys.path.insert(0, ".")
import torch

from model import build_model
from model.agent import PlanSimulateCheckReviseAgent
from model.counterfactual import swap_arm_and_run
from model.base import D_AE, D_CM, SOC_LIST, ATC_LIST


def encode_visit_for_match(visit):
    """Multi-hot binary vector for AE+Conmed (used for visit similarity)."""
    soc_idx = {s: i for i, s in enumerate(SOC_LIST)}
    atc_idx = {a: i for i, a in enumerate(ATC_LIST)}
    v = torch.zeros(D_AE + D_CM)
    for ae in visit.get("aes", []):
        if ae.get("soc") in soc_idx:
            v[soc_idx[ae["soc"]]] = 1.0
    for cm in visit.get("conmeds", []):
        if cm.get("atc_l1") in atc_idx:
            v[D_AE + atc_idx[cm["atc_l1"]]] = 1.0
    return v


def collect_visits(patients, max_per_patient=20):
    """Concat all visits across patients into one tensor."""
    rows = []
    for p in patients:
        for v in p["visits"][:max_per_patient]:
            rows.append(encode_visit_for_match(v))
    return torch.stack(rows) if rows else torch.zeros(0, D_AE + D_CM)


def presence_disclosure(known_visits: torch.Tensor, synth_visits: torch.Tensor,
                        thresh: float = 0.95) -> float:
    """For each known visit, find its most similar synth visit; count as matched
    if cosine similarity >= thresh."""
    if known_visits.numel() == 0 or synth_visits.numel() == 0:
        return 0.0
    kn = known_visits / (known_visits.norm(dim=1, keepdim=True) + 1e-8)
    sn = synth_visits / (synth_visits.norm(dim=1, keepdim=True) + 1e-8)
    sim = kn @ sn.T   # [K, S]
    max_sim = sim.max(dim=1).values
    return float((max_sim >= thresh).float().mean())


def attribute_disclosure(known_visits: torch.Tensor, synth_visits: torch.Tensor,
                         frac_known: float = 0.2, k: int = 5) -> float:
    """Hide (1-frac_known) features of each known visit; predict via majority vote
    over k nearest synth visits using ONLY the known features. Sensitivity =
    fraction of correctly inferred hidden features."""
    if known_visits.numel() == 0 or synth_visits.numel() == 0:
        return 0.0
    D = known_visits.size(1)
    n_known = max(1, int(D * frac_known))
    rng = random.Random(42)
    correct = 0; total = 0
    for kv in known_visits:
        # Random feature mask
        idxs = list(range(D)); rng.shuffle(idxs)
        known_idx = idxs[:n_known]
        hidden_idx = idxs[n_known:]
        # Distance over only known features
        dist = ((synth_visits[:, known_idx] - kv[known_idx]) ** 2).sum(dim=1)
        topk_idx = dist.topk(min(k, dist.size(0)), largest=False).indices
        votes = synth_visits[topk_idx][:, hidden_idx].mean(dim=0)  # [|hidden|]
        votes_pred = (votes >= 0.5).float()
        truth = kv[hidden_idx]
        # Sensitivity: fraction of POSITIVE features correctly inferred
        pos_mask = (truth == 1)
        if pos_mask.sum() > 0:
            correct += int((votes_pred[pos_mask] == 1).sum())
            total += int(pos_mask.sum())
    return correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n_known", type=int, default=20, help="Patients with known records (training)")
    ap.add_argument("--n_synth", type=int, default=50, help="Patients to generate synth from")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    print(f"Loading {args.ckpt}...")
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
    m.load_state_dict(ck["model_state_dict"])
    m.eval()
    m = m.to(args.device)

    # Load BC1 train patients (known to attacker)
    rng = random.Random(0)
    all_patients = []
    with open("data/BC1_unified.jsonl", encoding="utf-8") as f:
        for line in f:
            all_patients.append(json.loads(line))
    rng.shuffle(all_patients)
    known_patients = all_patients[:args.n_known]
    synth_seed_patients = all_patients[args.n_known:args.n_known + args.n_synth]

    # Encode known visits
    known_v = collect_visits(known_patients)
    print(f"Known visits: {known_v.size(0)}")

    # Generate synth via agent (counterfactual on synth_seed_patients in their real arm)
    agent = PlanSimulateCheckReviseAgent(m, device=args.device, max_iters=3)
    synth_visits_all = []
    for i, p in enumerate(synth_seed_patients):
        log, state = swap_arm_and_run(agent, p, new_arm=p["arm_label"], n_cycles=8)
        for v in state.visits_so_far:
            if v.get("visit_type") == "treatment":
                synth_visits_all.append(encode_visit_for_match(v))
        if (i + 1) % 10 == 0:
            print(f"  generated synth from {i+1}/{len(synth_seed_patients)} patients")
    synth_v = torch.stack(synth_visits_all) if synth_visits_all else torch.zeros(0, D_AE + D_CM)
    print(f"Synth visits: {synth_v.size(0)}")

    pd_score = presence_disclosure(known_v, synth_v, thresh=0.95)
    ad_score = attribute_disclosure(known_v, synth_v, frac_known=0.2, k=5)

    print(f"\n=== Privacy assessment ===")
    print(f"  Presence disclosure sensitivity (cosine >=0.95): {pd_score:.4f}")
    print(f"  Attribute disclosure mean sensitivity:           {ad_score:.4f}")
    print(f"  TWIN paper reference: PD ~0.2 (low risk), AD ~0.27 (low risk)")

    out_dir = Path(args.ckpt).parent / "privacy_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "privacy.json", "w") as f:
        json.dump({
            "n_known_patients": args.n_known,
            "n_synth_patients": args.n_synth,
            "n_known_visits": int(known_v.size(0)),
            "n_synth_visits": int(synth_v.size(0)),
            "presence_disclosure": pd_score,
            "attribute_disclosure": ad_score,
        }, f, indent=2)
    print(f"\nSaved to {out_dir}/")


if __name__ == "__main__":
    main()
