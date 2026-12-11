"""
Plan-Simulate-Check-Revise agentic loop.

This implements the "Plan--Simulate--Check--Revise Loop" subsection of the
paper's Methodology (pseudocode in the appendix of the extended version, "Plan--Simulate--Check--Revise
Pseudocode"):
  Plan     : protocol_spec + patient state -> next-visit treatment plan
  Simulate : base generator forward 1+ steps under the plan -> trajectory
  Check    : protocol_spec rules + trajectory -> list[Violation]
  Revise   : violations -> revised plan (dose reduce / delay / drug switch / discontinue)
  run_loop : iterate Plan->Simulate->Check->Revise until clean or max_iters

Design notes:
  - Plan / Check / Revise are RULE-DRIVEN (deterministic, from protocol JSON).
  - Simulate is DATA-DRIVEN (uses BaseGenerator).
  - The decision log is the headline output for the Agentic Loop experiment.
"""
from __future__ import annotations
import copy, json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import torch

from .base import (
    BaseGenerator, encode_visit, encode_baseline,
    SOC_LIST, ATC_LIST, DRUG_CLASSES, LAB_LIST, LAB_IDX, SOC_IDX, ATC_IDX, DC_IDX,
    DRUG_TO_CLASS, D_LAB, D_LAB_GRADE,
)


PROTO_DIR = Path(__file__).resolve().parent.parent / "protocol_spec"


# =============================================================================
# Data classes
# =============================================================================
@dataclass
class Plan:
    cycle_number: int
    regimen_label: str
    treatments: list  # list of {drug, dose_value, dose_unit, route}
    expected_day: int
    rationale: str = ""

    def to_dict(self): return asdict(self)


@dataclass
class SimulatedStep:
    day_from_c1d1: int
    treatments: list
    aes: list           # [{term, soc, grade}]
    conmeds: list       # [{drug, atc_l1}]
    labs: list          # [{test, value, ctcae_grade}]
    delta_days_from_prev: int = 0
    ae_prob: list = None   # per-SOC P(AE=1) at the predicted position (for prob-based E2 marginals)
    cm_prob: list = None   # per-ATC P(Conmed=1)
    ae_grade_prob: list = None  # per-SOC P(g1..g4 | present), [D_AE,4] (exp 2 severe-AE)

    def to_dict(self): return asdict(self)


@dataclass
class Violation:
    rule_id: str
    rule_type: str             # "safety_threshold" | "off_treatment_trigger"
    description: str
    recommended_action: str
    details: dict = field(default_factory=dict)

    def to_dict(self): return asdict(self)


@dataclass
class AgentLogEntry:
    iteration: int
    plan: dict
    simulated: dict | None
    violations: list
    revised_plan: dict | None
    final: bool = False

    def to_dict(self): return asdict(self)


# =============================================================================
# Patient state — running history of decisions and observations
# =============================================================================
@dataclass
class PatientState:
    trial: str
    arm_label: str
    baseline: dict
    visits_so_far: list                          # full visit dicts (history)
    cumulative_treatment_delay: int = 0
    reductions_per_drug: dict = field(default_factory=dict)  # drug -> int
    fn_events: int = 0                                       # febrile neutropenia count
    g3_diarrhea_events: int = 0
    cumulative_doses: dict = field(default_factory=dict)     # drug -> sum
    on_gcsf_prophylaxis: bool = False
    is_off_treatment: bool = False
    off_treatment_reason: str = ""

    @property
    def cycle_number(self) -> int:
        cycles = [v.get("cycle_number") for v in self.visits_so_far
                  if v.get("cycle_number") is not None]
        return max(cycles, default=0)

    @property
    def last_day(self) -> int:
        if not self.visits_so_far: return 0
        return max(v["day_from_c1d1"] for v in self.visits_so_far)


# =============================================================================
# Agent
# =============================================================================
class PlanSimulateCheckReviseAgent:
    """Plan-Simulate-Check-Revise agent with configurable Check input granularity.

    check_mode controls how the rule-based Check stage interprets the simulator's
    output (analyzed in §5.6.3 ablation):

      "stochastic" (default, headline):
          Check reads a single Bernoulli sample of AE / Conmed and a single
          multinomial sample of lab grade. Subject to false-positive triggers
          and false-negative misses from per-step sampling noise.

      "expected" (B4, recommended robust mode):
          Check reads the underlying P(AE=1) and P(lab_grade>=4) probabilities
          directly. Bernoulli/multinomial sampling is still applied to the
          *committed trajectory* (so E2 marginal diversity is preserved), but
          the control decision uses the denoised expectation. Equivalent to
          robust-control "noise stays in trajectory output, not in actuator".

      "threshold_05" (B1, negative-control variant):
          Check binarizes by P > 0.5. Cuts false positives but aggravates
          false negatives at p in (0, 0.5); included to demonstrate that
          simple thresholding is *not* the right answer (§5.6.3).

    expected_threshold_ae / lab control the trigger thresholds when
    check_mode="expected".
    """
    def __init__(self, generator: BaseGenerator, device: str = "cpu",
                 max_iters: int = 3,
                 check_mode: str = "stochastic",
                 expected_threshold_ae: float = 0.5,
                 expected_threshold_lab: float = 0.5):
        self.generator = generator.to(device)
        self.generator.eval()
        self.device = device
        self.max_iters = max_iters
        assert check_mode in ("stochastic", "expected", "threshold_05")
        self.check_mode = check_mode
        self.expected_threshold_ae = expected_threshold_ae
        self.expected_threshold_lab = expected_threshold_lab
        self.protocols = self._load_protocols()

    @staticmethod
    def _load_protocols() -> dict:
        out = {}
        for f in PROTO_DIR.glob("*.json"):
            spec = json.load(open(f, encoding="utf-8"))
            out[spec["trial"]] = spec
        return out

    # -------------------- Plan --------------------
    def plan(self, state: PatientState) -> Plan:
        """Build next-visit plan from protocol spec + patient state."""
        spec = self.protocols[state.trial]
        cycle_num = state.cycle_number + 1

        # Determine which regimen this cycle uses
        seq = spec["arm_to_regimen_sequence"].get(state.arm_label)
        if isinstance(seq, list):
            if cycle_num - 1 >= len(seq):
                return Plan(cycle_num, "END", [], state.last_day,
                            f"All {len(seq)} cycles completed per arm {state.arm_label}.")
            regimen_name = seq[cycle_num - 1]
        elif isinstance(seq, str) and seq.startswith("repeat_"):
            regimen_name = seq.replace("repeat_", "").split("_")[0]
            # Check max cycles
            if "max_cycles" in spec and cycle_num > spec["max_cycles"]:
                return Plan(cycle_num, "END", [], state.last_day,
                            f"Max {spec['max_cycles']} cycles reached.")
            # Find a key in regimens that fits
            for k in spec["regimens"]:
                if k.startswith(regimen_name) or regimen_name in k:
                    regimen_name = k
                    break
        else:
            regimen_name = list(spec["regimens"].keys())[0]

        if regimen_name not in spec["regimens"]:
            return Plan(cycle_num, "END", [], state.last_day,
                        f"Regimen {regimen_name} not defined in spec.")

        regimen = spec["regimens"][regimen_name]
        cycle_days = regimen.get("cycle_days", spec["cycle_days_default"])
        next_day = state.last_day + cycle_days + state.cumulative_treatment_delay

        # Build treatments with current per-drug dose levels
        treatments = []
        for d in regimen["drugs"]:
            drug = d["drug"]
            levels = spec["dose_levels"].get(drug, [d["dose_value"]])
            n_red = state.reductions_per_drug.get(drug, 0)
            level_idx = min(n_red, len(levels) - 1)
            current_dose = levels[level_idx]
            treatments.append({
                "drug": drug,
                "dose_value": current_dose,
                "dose_unit": d["dose_unit"],
                "route": d["route"],
                "regimen_label": regimen_name,
            })

        return Plan(
            cycle_number=cycle_num,
            regimen_label=regimen_name,
            treatments=treatments,
            expected_day=int(next_day),
            rationale=f"Per arm {state.arm_label}, cycle {cycle_num} = regimen {regimen_name}.",
        )

    # -------------------- Simulate --------------------
    @torch.no_grad()
    def simulate(self, state: PatientState, plan: Plan) -> SimulatedStep:
        """Forward one step of generator with plan's treatments + state's history."""
        # Build a synthetic "next visit" with the planned treatments,
        # then encode the full history including this synthetic visit's treatments
        # (pre-AE/conmed/lab — those are what we want to predict).

        # Synthetic visit reflecting the plan (pre-fill treatments only)
        synth_visit = {
            "day_from_c1d1": plan.expected_day,
            "delta_days_from_prev": plan.expected_day - state.last_day,
            "cycle_number": plan.cycle_number,
            "visit_type": "treatment",
            "treatments": plan.treatments,
            "aes": [], "conmeds": [], "labs": [], "vitals": {},
        }

        history = state.visits_so_far + [synth_visit]
        # Encode the full history
        encoded = [encode_visit(v) for v in history]
        T = len(encoded)
        batch = {
            "ae":        torch.stack([e["ae"] for e in encoded]).unsqueeze(0),
            "cm":        torch.stack([e["cm"] for e in encoded]).unsqueeze(0),
            "tx":        torch.stack([e["tx"] for e in encoded]).unsqueeze(0),
            "lab_val":   torch.stack([e["lab_val"] for e in encoded]).unsqueeze(0),
            "lab_grade": torch.stack([e["lab_grade"] for e in encoded]).unsqueeze(0),
            "lab_mask":  torch.stack([e["lab_mask"] for e in encoded]).unsqueeze(0),
            "dt":        torch.stack([e["dt"] for e in encoded]).unsqueeze(0),
            "baseline":  encode_baseline({"baseline": state.baseline}).unsqueeze(0),
            "mask":      torch.ones(1, T),
            "trial":     [state.trial],
            "patient_id":["agent_run"],
            "T":         torch.tensor([T]),
        }
        batch = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

        # Always request raw probabilities so Check can use them under "expected"
        # or "threshold_05" mode. Trajectory-committed AE/CM/lab are still the
        # Bernoulli/multinomial sample (preserves E2 marginal diversity).
        out = self.generator.sample(batch, n_steps=1, return_probs=True)
        # We use prediction at position [-2] (index T-2) to predict position T-1 (last visit's reactions)
        ae_vec   = out["ae"][0, -2]
        cm_vec   = out["cm"][0, -2]
        lab_grade= out["lab_grade"][0, -2]   # [9]

        # Stash raw probabilities (B4 / B1 ablation reads these in Check)
        ae_prob   = out.get("ae_prob",   torch.zeros_like(ae_vec))[0, -2]
        cm_prob   = out.get("cm_prob",   torch.zeros_like(cm_vec))[0, -2]
        lab_prob  = out.get("lab_grade_prob",
                             torch.zeros(D_LAB, D_LAB_GRADE, device=ae_vec.device))[0, -2]
        self._last_probs = {
            "ae": ae_prob.detach().cpu(),
            "cm": cm_prob.detach().cpu(),
            "lab_grade": lab_prob.detach().cpu(),  # [9, 5]
        }

        # Decode to event lists. Grade comes from the ordinal grade head (exp 2):
        # sample from P(g1..g4 | present) so the trajectory's severe-AE rate is
        # faithful (argmax collapses to the majority grade). Falls back to the old
        # constant 2 for grade-head-less checkpoints.
        ae_grade_prob = out.get("ae_grade_prob")
        ae_gp_at = ae_grade_prob[0, -2] if ae_grade_prob is not None else None  # [D_AE,4]
        decoded_aes = []
        for i, on in enumerate(ae_vec.tolist()):
            if on > 0.5:
                if ae_gp_at is not None:
                    g = int(torch.multinomial(ae_gp_at[i], 1).item()) + 1  # class 0..3 -> grade 1..4
                else:
                    g = 2
                decoded_aes.append({"term": SOC_LIST[i], "soc": SOC_LIST[i], "grade": g})

        decoded_cm = [{"drug": ATC_LIST[i], "atc_l1": ATC_LIST[i]}
                      for i, on in enumerate(cm_vec.tolist()) if on > 0.5]

        decoded_labs = []
        for i, g in enumerate(lab_grade.tolist()):
            if g >= 1:  # only emit abnormal lab grades
                decoded_labs.append({"test": LAB_LIST[i], "value": None, "ctcae_grade": int(g)})

        return SimulatedStep(
            day_from_c1d1=plan.expected_day,
            treatments=plan.treatments,
            aes=decoded_aes,
            conmeds=decoded_cm,
            labs=decoded_labs,
            delta_days_from_prev=synth_visit["delta_days_from_prev"],
            ae_prob=ae_prob.detach().cpu().tolist(),
            cm_prob=cm_prob.detach().cpu().tolist(),
            ae_grade_prob=(ae_gp_at.detach().cpu().tolist() if ae_gp_at is not None else None),
        )

    # -------------------- Check --------------------
    def _lab_grade_signal(self, sim: SimulatedStep, test: str, grade_min: int) -> tuple[bool, dict]:
        """Returns (rule_should_fire, debug_info) for a lab grade rule.
        check_mode determines whether the trigger uses sampled grade ("stochastic"),
        the expected probability of grade >= grade_min ("expected"), or a P > 0.5
        binarization ("threshold_05")."""
        if self.check_mode == "stochastic":
            sampled = {l["test"]: l["ctcae_grade"] for l in sim.labs}
            g = sampled.get(test, 0) or 0
            return (g >= grade_min, {"sampled_grade": g})
        # expected/threshold modes need raw probabilities
        if not getattr(self, "_last_probs", None) or test not in LAB_IDX:
            return (False, {"reason": "no probs available or unknown lab"})
        lab_p = self._last_probs["lab_grade"]              # [9, 5]
        i = LAB_IDX[test]
        # P(grade >= grade_min) under softmax
        p_ge = float(lab_p[i, grade_min:].sum())
        if self.check_mode == "expected":
            return (p_ge > self.expected_threshold_lab, {"P_ge_grade_min": p_ge})
        if self.check_mode == "threshold_05":
            return (p_ge > 0.5, {"P_ge_grade_min": p_ge})
        return (False, {})

    def _ae_signal(self, sim: SimulatedStep, rule: dict) -> tuple[bool, dict]:
        """Returns (fire, info) for an AE rule. Stochastic mode uses the
        Bernoulli-sampled multi-hot via sim.aes; non-stochastic modes use the
        SOC-level P(AE=1) from self._last_probs["ae"]."""
        if self.check_mode == "stochastic":
            for ae in sim.aes:
                term_match = ("ae_term" in rule and rule["ae_term"].upper() in ae["term"].upper())
                kw_match = ("ae_term_keywords" in rule and
                             any(kw in ae["term"].upper() for kw in rule["ae_term_keywords"]))
                soc_match = ("ae_soc" in rule and ae.get("soc") == rule["ae_soc"])
                if (term_match or kw_match or
                    (soc_match and ("ae_term" not in rule and "ae_term_keywords" not in rule))):
                    if ae.get("grade", 0) >= rule.get("ae_grade_min", 1):
                        return (True, {"ae": ae})
            return (False, {})
        # expected / threshold_05 modes: read SOC-level P(AE=1)
        if not getattr(self, "_last_probs", None):
            return (False, {})
        ae_p = self._last_probs["ae"]                        # [24]
        # Identify candidate SOC indices for this rule
        targets: list[int] = []
        if "ae_soc" in rule and rule["ae_soc"] in SOC_IDX:
            targets = [SOC_IDX[rule["ae_soc"]]]
        elif "ae_term" in rule:
            term = rule["ae_term"].upper()
            targets = [i for i, soc in enumerate(SOC_LIST) if term in soc.upper()]
        elif "ae_term_keywords" in rule:
            kws = [kw.upper() for kw in rule["ae_term_keywords"]]
            targets = [i for i, soc in enumerate(SOC_LIST)
                       if any(kw in soc.upper() for kw in kws)]
        if not targets:
            return (False, {})
        # The model outputs P(any AE in this SOC = 1) at the SOC-multi-hot level;
        # there is no per-grade AE probability head, so we treat the rule's
        # ae_grade_min as a presence requirement and use the SOC P directly.
        max_p = max(float(ae_p[i]) for i in targets)
        thresh = (self.expected_threshold_ae if self.check_mode == "expected" else 0.5)
        return (max_p > thresh, {"P_ae_max": max_p, "targets": [SOC_LIST[i] for i in targets]})

    def check(self, state: PatientState, sim: SimulatedStep) -> list[Violation]:
        """Apply trial-specific safety thresholds + off-treatment triggers.

        Under check_mode="expected" (B4) and "threshold_05" (B1), Lab and AE
        rules consult the simulator's raw probabilities (stashed by simulate())
        rather than the single-sample multi-hot. Off-treatment triggers and
        accumulated-state rules (cumulative_delay) are mode-independent."""
        spec = self.protocols[state.trial]
        violations = []

        # 1. Safety-threshold rules
        for rule in spec["safety_thresholds"]:
            if "test" in rule:
                fire, info = self._lab_grade_signal(sim, rule["test"], rule["lab_grade_min"])
                if fire:
                    violations.append(Violation(
                        rule_id=rule["id"], rule_type="safety_threshold",
                        description=f"{rule['test']} grade signal (mode={self.check_mode}, info={info})",
                        recommended_action=rule.get("action") or rule.get("action_sequence", ["unknown"])[0],
                        details={"test": rule["test"], "rule": rule, **info},
                    ))
            elif "ae_term" in rule or "ae_term_keywords" in rule or "ae_soc" in rule:
                fire, info = self._ae_signal(sim, rule)
                if fire:
                    violations.append(Violation(
                        rule_id=rule["id"], rule_type="safety_threshold",
                        description=f"AE rule fired (mode={self.check_mode}, info={info})",
                        recommended_action=rule.get("action") or rule.get("action_sequence", ["unknown"])[0],
                        details={"rule": rule, **info},
                    ))

        # 2. Off-treatment triggers (mode-independent, accumulated state)
        if state.cumulative_treatment_delay > spec.get("max_delay_days", 14):
            violations.append(Violation(
                rule_id="delay_exceeded",
                rule_type="off_treatment_trigger",
                description=f"Cumulative delay {state.cumulative_treatment_delay} > {spec.get('max_delay_days',14)} days",
                recommended_action="discontinue",
                details={"cumulative_delay": state.cumulative_treatment_delay},
            ))

        return violations

    # -------------------- Revise --------------------
    def revise(self, state: PatientState, plan: Plan, violations: list[Violation]) -> Plan | None:
        """Apply most-conservative revision based on violations.
        Returns revised Plan, or None if patient should go off treatment."""
        if not violations:
            return plan

        # If any violation says discontinue (or off_treatment_trigger), stop.
        for v in violations:
            if v.recommended_action == "discontinue" or v.rule_type == "off_treatment_trigger":
                state.is_off_treatment = True
                state.off_treatment_reason = v.rule_id
                return None

        revised = copy.deepcopy(plan)
        spec = self.protocols[state.trial]
        max_red = spec.get("max_reductions_per_drug", 1)

        for v in violations:
            action = v.recommended_action
            # Most-conservative actions per type
            if "delay" in action and "reduce" not in action:
                revised.expected_day += 7
                state.cumulative_treatment_delay += 7
                revised.rationale += f" | DELAY +7d due to {v.rule_id}"
            elif "gcsf" in action:
                state.on_gcsf_prophylaxis = True
                revised.rationale += f" | ADD G-CSF prophylaxis due to {v.rule_id}"
            elif "reduce" in action or "dose_reduce" in action:
                # Reduce dose for affected drugs
                for tx in revised.treatments:
                    drug = tx["drug"]
                    cur_red = state.reductions_per_drug.get(drug, 0)
                    if cur_red < max_red:
                        levels = spec["dose_levels"].get(drug, [tx["dose_value"]])
                        new_idx = min(cur_red + 1, len(levels) - 1)
                        if new_idx > cur_red and levels[new_idx] is not None:
                            tx["dose_value"] = levels[new_idx]
                            state.reductions_per_drug[drug] = new_idx
                            revised.rationale += f" | REDUCE {drug} to {levels[new_idx]} due to {v.rule_id}"
                    else:
                        # Already at max reduction → off treatment
                        state.is_off_treatment = True
                        state.off_treatment_reason = f"max_reduction_{drug}_{v.rule_id}"
                        return None
            else:
                revised.rationale += f" | (no specific action mapped for {action})"

        return revised

    # -------------------- run_loop --------------------
    def run_loop(self, state: PatientState) -> tuple[list[AgentLogEntry], PatientState]:
        """Iterate Plan->Simulate->Check->Revise until clean plan or max_iters."""
        log = []
        plan = self.plan(state)
        if plan.regimen_label == "END":
            log.append(AgentLogEntry(0, plan.to_dict(), None, [], None, final=True))
            return log, state

        for it in range(self.max_iters):
            sim = self.simulate(state, plan)
            vios = self.check(state, sim)
            if not vios:
                log.append(AgentLogEntry(it, plan.to_dict(), sim.to_dict(), [], None, final=True))
                # Commit: append to history
                state.visits_so_far.append({
                    "day_from_c1d1": sim.day_from_c1d1,
                    "delta_days_from_prev": sim.delta_days_from_prev,
                    "cycle_number": plan.cycle_number,
                    "visit_type": "treatment",
                    "treatments": sim.treatments,
                    "aes": sim.aes, "conmeds": sim.conmeds, "labs": sim.labs,
                    "ae_prob": sim.ae_prob, "cm_prob": sim.cm_prob,
                    "ae_grade_prob": sim.ae_grade_prob,
                    "vitals": {},
                })
                return log, state

            revised = self.revise(state, plan, vios)
            log.append(AgentLogEntry(
                it, plan.to_dict(), sim.to_dict(),
                [v.to_dict() for v in vios],
                revised.to_dict() if revised else None,
                final=(revised is None),
            ))
            if revised is None:
                return log, state
            plan = revised

        # max_iters exhausted; commit last plan
        log[-1].final = True
        state.visits_so_far.append({
            "day_from_c1d1": plan.expected_day,
            "delta_days_from_prev": plan.expected_day - state.last_day,
            "cycle_number": plan.cycle_number,
            "visit_type": "treatment_with_revisions",
            "treatments": plan.treatments,
            "aes": [], "conmeds": [], "labs": [], "vitals": {},
        })
        return log, state
