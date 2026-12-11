"""
E5 Agentic loop metrics.

Metrics:
  (a) Protocol-consistency rate
        Fraction of generated treatments where all dose values are within
        the protocol's allowed dose levels.

  (b) Safety-violation rate before vs after revise
        - "raw violations": total Check violations across all iterations
        - "after revise": violations that persisted into final committed plan
                         (i.e. not resolved by revise)
        - rate = after_revise / raw

  (c) Revision plausibility (LLM judge): deferred — requires API.

Output:
  runs/{ckpt}/e5_eval/agentic_metrics.json
"""
import argparse, json
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0, ".")
import torch

from model import build_model
from model.agent import PlanSimulateCheckReviseAgent, PatientState

ARMS = ["AC_CMF", "AC_ONLY", "A_ONLY", "CMF_ONLY"]


def load_ckpt(path: str, device: str):
    ck = torch.load(path, map_location=device, weights_only=False)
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
    return m, cfg


def run_full_trajectory(agent: PlanSimulateCheckReviseAgent, patient: dict, n_cycles: int = 8):
    """Run agent through full protocol for one patient. Return all log entries + final state."""
    initial = [v for v in patient["visits"] if v.get("visit_type") == "baseline"]
    state = PatientState(
        trial=patient["trial_label"],
        arm_label=patient["arm_label"],
        baseline=patient["baseline"],
        visits_so_far=initial,
    )
    full_log = []
    for _ in range(n_cycles):
        if state.is_off_treatment:
            break
        log, state = agent.run_loop(state)
        full_log.extend(log)
        if log and log[-1].plan.get("regimen_label") == "END":
            break
    return full_log, state


def compute_metrics(log, state, agent: PlanSimulateCheckReviseAgent):
    """Compute (a) protocol-consistency, (b) violation pre/post-revise.
    Also returns per-rule_id raw and final violation counts so the
    P0#4 rule-coverage audit and P1#3 per-rule breakdown can use the trace."""
    spec = agent.protocols.get(state.trial)
    dose_levels = spec.get("dose_levels", {}) if spec else {}

    n_iters = len(log)
    n_planned_treatments = 0
    n_consistent_treatments = 0
    raw_violations = 0
    final_violations = 0
    raw_rule_id_counts = {}    # rule_id -> count across ALL iters
    final_rule_id_counts = {}  # rule_id -> count on committed iters
    resolved_rule_id_counts = {}  # rule_id -> resolution count (raw - final)

    final_idx_per_cycle = {}
    for i, e in enumerate(log):
        cyc = e.plan.get("cycle_number")
        if e.final and cyc is not None:
            final_idx_per_cycle[cyc] = i
        for tx in e.plan.get("treatments", []):
            n_planned_treatments += 1
            allowed = dose_levels.get(tx.get("drug"), [])
            if not allowed:
                n_consistent_treatments += 1
                continue
            dose = tx.get("dose_value")
            if dose is None or any(abs(dose - a) < 1e-6 for a in allowed if a is not None):
                n_consistent_treatments += 1
        raw_violations += len(e.violations)
        for v in e.violations:
            rid = v.get("rule_id", "?")
            raw_rule_id_counts[rid] = raw_rule_id_counts.get(rid, 0) + 1

    for cyc, idx in final_idx_per_cycle.items():
        final_violations += len(log[idx].violations)
        for v in log[idx].violations:
            rid = v.get("rule_id", "?")
            final_rule_id_counts[rid] = final_rule_id_counts.get(rid, 0) + 1

    for rid, raw_c in raw_rule_id_counts.items():
        resolved_rule_id_counts[rid] = raw_c - final_rule_id_counts.get(rid, 0)

    return {
        "n_iters": n_iters,
        "n_cycles_committed": len(final_idx_per_cycle),
        "n_planned_treatments": n_planned_treatments,
        "n_consistent_treatments": n_consistent_treatments,
        "consistency_rate": (n_consistent_treatments / n_planned_treatments) if n_planned_treatments else None,
        "raw_violations": raw_violations,
        "final_violations": final_violations,
        "violation_resolution_rate": ((raw_violations - final_violations) / raw_violations)
                                     if raw_violations else None,
        "cumulative_delay_days": state.cumulative_treatment_delay,
        "n_dose_reductions": sum(state.reductions_per_drug.values()),
        "off_treatment": state.is_off_treatment,
        "off_reason": state.off_treatment_reason,
        "raw_rule_id_counts": raw_rule_id_counts,
        "final_rule_id_counts": final_rule_id_counts,
        "resolved_rule_id_counts": resolved_rule_id_counts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n_patients", type=int, default=50)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--trial", default="BC1")
    ap.add_argument("--counterfactual", action="store_true",
                    help="Run each patient × all 4 BC1 arms (not just real arm)")
    ap.add_argument("--no_revise", action="store_true",
                    help="ABLATION: skip Revise stage. Plan→Simulate→Check then commit raw plan.")
    ap.add_argument("--check_mode", choices=["stochastic", "expected", "threshold_05"],
                    default="stochastic",
                    help="ABLATION (§5.6.3): how Check reads the simulator output. "
                         "stochastic = Bernoulli sample (default headline); "
                         "expected = P(AE)/P(grade) > threshold_lab/_ae (B4 robust); "
                         "threshold_05 = P > 0.5 binarization (B1 negative control).")
    ap.add_argument("--out_subdir", default="e5_eval",
                    help="Subdir under ckpt parent for outputs (e.g. e5_eval_no_revise).")
    args = ap.parse_args()

    print(f"Loading {args.ckpt}...")
    model, cfg = load_ckpt(args.ckpt, args.device)
    model = model.to(args.device)
    max_iters = 1 if args.no_revise else 3
    agent = PlanSimulateCheckReviseAgent(model, device=args.device, max_iters=max_iters,
                                          check_mode=args.check_mode)
    if args.no_revise:
        agent.revise = lambda state, plan, vios: plan
        print("  ABLATION MODE: revise disabled (max_iters=1, revise=identity)")
    if args.check_mode != "stochastic":
        print(f"  ABLATION MODE: check_mode={args.check_mode}")

    data_path = Path("data") / f"{args.trial}_unified.jsonl"
    patients = []
    with open(data_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= args.n_patients: break
            patients.append(json.loads(line))

    arms_to_test = ARMS if (args.counterfactual and args.trial == "BC1") else [None]
    rows = []
    print(f"\nRunning {len(patients)} patients × {len(arms_to_test)} arms ...")
    for pi, p in enumerate(patients):
        for arm in arms_to_test:
            if arm:
                p_eval = dict(p); p_eval["arm_label"] = arm
            else:
                p_eval = p
            log, state = run_full_trajectory(agent, p_eval, n_cycles=8)
            m = compute_metrics(log, state, agent)
            m["patient_id"] = p["patient_id"]
            m["eval_arm"] = state.arm_label
            rows.append(m)
        if (pi + 1) % 10 == 0:
            print(f"  done {pi+1}/{len(patients)}")

    # Aggregate
    def safe_mean(vals):
        vs = [v for v in vals if v is not None]
        return sum(vs) / len(vs) if vs else None

    agg = {
        "n_patients": len(patients),
        "n_arms_tested": len(arms_to_test),
        "n_runs": len(rows),
        "consistency_rate_mean": safe_mean(r["consistency_rate"] for r in rows),
        "raw_violations_per_patient_mean": safe_mean(r["raw_violations"] for r in rows),
        "final_violations_per_patient_mean": safe_mean(r["final_violations"] for r in rows),
        "violation_resolution_rate_mean": safe_mean(r["violation_resolution_rate"] for r in rows),
        "cumulative_delay_days_mean": safe_mean(r["cumulative_delay_days"] for r in rows),
        "n_dose_reductions_mean": safe_mean(r["n_dose_reductions"] for r in rows),
        "off_treatment_rate": sum(1 for r in rows if r["off_treatment"]) / max(len(rows), 1),
        "n_cycles_committed_mean": safe_mean(r["n_cycles_committed"] for r in rows),
    }

    print("\n=== E5 Agentic loop metrics ===")
    for k, v in agg.items():
        if isinstance(v, float):
            print(f"  {k:<40s}: {v:.4f}")
        else:
            print(f"  {k:<40s}: {v}")

    out_dir = Path(args.ckpt).parent / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "agentic_metrics.json", "w") as f:
        json.dump({"aggregate": agg, "per_run": rows,
                   "ablation_no_revise": args.no_revise}, f, indent=2, default=str)
    print(f"\nSaved to {out_dir}/")


if __name__ == "__main__":
    main()
