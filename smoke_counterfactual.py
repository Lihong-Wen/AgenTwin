"""Smoke: 1 BC1 patient × 4 arms, compare summary stats across counterfactuals."""
import sys, json
sys.path.insert(0, ".")
from model import build_model
from model.agent import PlanSimulateCheckReviseAgent
from model.counterfactual import swap_arm_and_run, trajectory_summary

with open("data/BC1_unified.jsonl", encoding="utf-8") as f:
    p = json.loads(f.readline())

print(f"=== Patient: {p['patient_id']} (real arm = {p['arm_label']}) ===\n")

model = build_model("transformer_cpm", use_protocol=False)
agent = PlanSimulateCheckReviseAgent(model, device="cpu", max_iters=3)

# All BC1 arms (excluding NO_CHEMO since it has no treatments)
arms = ["AC_CMF", "AC_ONLY", "A_ONLY", "CMF_ONLY"]
results = {}

for arm in arms:
    log, state = swap_arm_and_run(agent, p, new_arm=arm, n_cycles=8)
    summary = trajectory_summary(log, state)
    results[arm] = summary

# Print comparison table
print(f"{'Field':<26} | " + " | ".join(f"{a:>12}" for a in arms))
print("-" * (28 + 15 * len(arms)))
keys = ["cycles_planned", "iterations_total", "violations_total", "revisions_total",
        "ae_events_simulated", "abnormal_lab_events",
        "cumulative_delay_days", "n_committed_visits", "off_treatment"]
for k in keys:
    row = []
    for a in arms:
        v = results[a][k]
        row.append(f"{v}")
    print(f"{k:<26} | " + " | ".join(f"{v:>12}" for v in row))

print()
print("Cumulative doses (mg/m2 sum across cycles):")
all_drugs = sorted(set(d for r in results.values() for d in r["cumulative_doses_mg_m2"]))
print(f"{'Drug':<20} | " + " | ".join(f"{a:>12}" for a in arms))
for d in all_drugs:
    row = []
    for a in arms:
        v = results[a]["cumulative_doses_mg_m2"].get(d, 0)
        row.append(f"{v:>12.0f}")
    print(f"{d:<20} | " + " | ".join(row))
