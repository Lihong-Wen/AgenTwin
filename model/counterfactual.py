"""
Counterfactual arm-swap utilities (BC1 only — TWIN-style setup).

Given a patient observed under arm X, simulate their trajectory if they had
been on arm Y. Uses the agent's plan->simulate->check->revise loop, with
arm_label swapped. Used for E2 counterfactual experiments.
"""
from __future__ import annotations
import copy
from .agent import PlanSimulateCheckReviseAgent, PatientState


def swap_arm_and_run(agent: PlanSimulateCheckReviseAgent,
                     patient: dict,
                     new_arm: str,
                     n_cycles: int = 7) -> tuple[list, PatientState]:
    """
    Build a fresh PatientState for `patient` with arm = new_arm, then
    run agent.run_loop for up to n_cycles.

    Returns (concatenated_log_entries, final_state).
    """
    # Initialize from baseline visits only (preserve baseline events like surgery)
    initial = [v for v in patient["visits"] if v.get("visit_type") == "baseline"]
    state = PatientState(
        trial=patient["trial_label"],
        arm_label=new_arm,
        baseline=patient["baseline"],
        visits_so_far=copy.deepcopy(initial),
    )

    full_log = []
    for c in range(n_cycles):
        if state.is_off_treatment:
            break
        log, state = agent.run_loop(state)
        full_log.extend(log)
        # If last entry's plan was END, we've completed protocol
        if log and log[-1].plan.get("regimen_label") == "END":
            break
    return full_log, state


def trajectory_summary(log_entries: list, state: PatientState) -> dict:
    """Compute summary stats for one trajectory."""
    cycles_planned = sum(1 for e in log_entries if e.plan.get("regimen_label") not in (None, "END"))
    n_iters_total = len(log_entries)
    n_violations = sum(len(e.violations) for e in log_entries)
    n_revisions = sum(1 for e in log_entries if e.revised_plan is not None)
    cumulative_drugs = {}
    total_aes = 0
    total_abn_labs = 0
    for e in log_entries:
        if e.simulated:
            for tx in e.plan.get("treatments", []):
                d = tx.get("drug")
                v = tx.get("dose_value") or 0
                cumulative_drugs[d] = cumulative_drugs.get(d, 0) + (v or 0)
            total_aes += len(e.simulated.get("aes", []))
            total_abn_labs += len([l for l in e.simulated.get("labs", [])
                                   if (l.get("ctcae_grade") or 0) >= 2])
    return {
        "arm": state.arm_label,
        "cycles_planned": cycles_planned,
        "iterations_total": n_iters_total,
        "violations_total": n_violations,
        "revisions_total": n_revisions,
        "cumulative_doses_mg_m2": cumulative_drugs,
        "ae_events_simulated": total_aes,
        "abnormal_lab_events": total_abn_labs,
        "cumulative_delay_days": state.cumulative_treatment_delay,
        "reductions_per_drug": dict(state.reductions_per_drug),
        "on_gcsf_prophylaxis": state.on_gcsf_prophylaxis,
        "off_treatment": state.is_off_treatment,
        "off_treatment_reason": state.off_treatment_reason,
        "n_committed_visits": len(state.visits_so_far),
    }
