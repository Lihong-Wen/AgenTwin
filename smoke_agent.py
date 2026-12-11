"""Smoke test the agentic loop on 1 BC1 patient for 2 cycles.
Expected output: a readable decision log showing Plan -> Simulate -> Check -> Revise."""
import sys, json
sys.path.insert(0, ".")
import torch
from model import build_model
from model.agent import PlanSimulateCheckReviseAgent, PatientState

# Load 1 BC1 patient (first in unified.jsonl)
with open("data/BC1_unified.jsonl", encoding="utf-8") as f:
    p = json.loads(f.readline())

print(f"=== Patient: {p['patient_id']} (arm={p['arm_label']}) ===")
print(f"  baseline keys: {list(p['baseline'].keys())}")
print(f"  visits available in unified data: {len(p['visits'])}")
print()

# Initialize state with first 1 visit (baseline) only — agent will plan cycles from here
initial_visits = [v for v in p["visits"] if v["visit_type"] == "baseline"][:1]
state = PatientState(
    trial="BC1",
    arm_label=p["arm_label"],
    baseline=p["baseline"],
    visits_so_far=initial_visits,
)

# Build model (use random weights — smoke test of plumbing, not real predictions)
model = build_model("transformer_cpm", use_protocol=False)
agent = PlanSimulateCheckReviseAgent(model, device="cpu", max_iters=3)

# Run 2 cycles
print("=== Running agentic loop for 2 cycles ===\n")
all_logs = []
for cycle in range(2):
    if state.is_off_treatment:
        print(f"[Cycle {cycle+1}] off treatment: {state.off_treatment_reason}")
        break
    print(f"--- Cycle {cycle + 1} ---")
    log, state = agent.run_loop(state)
    for i, entry in enumerate(log):
        plan = entry.plan
        print(f"  [iter {entry.iteration}] PLAN: cycle={plan['cycle_number']} regimen={plan['regimen_label']} "
              f"day={plan['expected_day']}")
        for tx in plan["treatments"]:
            print(f"           -> {tx['drug']} {tx['dose_value']} {tx['dose_unit']} {tx['route']}")
        if entry.simulated:
            sim = entry.simulated
            n_aes = len(sim["aes"])
            n_labs_abn = len([l for l in sim["labs"] if l.get("ctcae_grade", 0) >= 2])
            print(f"           SIMULATE: {n_aes} AEs, {n_labs_abn} abnormal labs (grade>=2)")
            if sim["aes"]:
                print(f"             AEs: {[(a['term'], a.get('grade')) for a in sim['aes'][:5]]}")
            if sim["labs"]:
                print(f"             Labs: {[(l['test'], l.get('ctcae_grade')) for l in sim['labs'][:5]]}")
        if entry.violations:
            print(f"           CHECK: {len(entry.violations)} violations")
            for v in entry.violations[:3]:
                print(f"             ! {v['rule_id']} -> action={v['recommended_action']}")
        if entry.revised_plan:
            print(f"           REVISE: {entry.revised_plan['rationale']}")
        if entry.final:
            print(f"           FINAL: committed.")
    all_logs.append([e.to_dict() if hasattr(e, 'to_dict') else e for e in log])
    print()

print(f"=== Final state ===")
print(f"  visits committed: {len(state.visits_so_far)}")
print(f"  cumulative delay: {state.cumulative_treatment_delay} days")
print(f"  reductions: {dict(state.reductions_per_drug)}")
print(f"  on G-CSF prophylaxis: {state.on_gcsf_prophylaxis}")
print(f"  off treatment: {state.is_off_treatment}  (reason: {state.off_treatment_reason})")
