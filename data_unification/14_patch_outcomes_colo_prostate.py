"""
P1/W3/(c): Patch COLO and PROSTATE unified.jsonl with real outcomes from raw ds.sas7bdat.
Also fix PROSTATE baseline (flat dict, not num/missing nested).

Mapping recovery:
- jsonl integer patient_id N == row N of DM sorted by RSUBJID (COLO) / USUBJID (PROSTATE)
- Verified via age/sex/RFSTDY match on first 5 patients of each trial.

Outcomes derived:
- death = any disposition event with DSDECOD in {DEAD, DEATH}
- progression = any disposition event with DSDECOD in {DISEASE PROGRESSION, PROGRESSION}
- off_treatment_reason = first disposition event end-of-treatment reason (mapped)
"""
import os, json, zipfile
from pathlib import Path
import pandas as pd

DATA = Path(r"data")

DEATH_CODES = {"DEAD", "DEATH"}
PROGRESSION_CODES = {"DISEASE PROGRESSION", "PROGRESSION"}
OFF_REASON_MAP = {
    "DEATH": "death", "DEAD": "death",
    "DISEASE PROGRESSION": "progression", "PROGRESSION": "progression",
    "ADVERSE EVENT": "toxicity",
    "SUBJECT'S REQUEST": "consent_withdrawn",
    "WITHDRAWAL BY SUBJECT": "consent_withdrawn",
    "POOR COMPLIANCE TO PROTOCOL": "other",
    "LOST TO FOLLOW-UP": "lost_to_followup",
    "SUBJECT LOST TO FOLLOW-UP": "lost_to_followup",
    "OTHER": "other",
    "OTHER REASON": "other",
    "COMPLETED": "completed_protocol",
    "COMPLETED FOLLOW-UP PERIOD": "completed_protocol",
    "COMPLETED STUDY TREATMENT PERIOD": "completed_protocol",
}


def extract_zip(zpath, member):
    tmpdir = Path(zpath).parent / "_tmp_extract"
    tmpdir.mkdir(exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        z.extract(member, tmpdir)
    return tmpdir / member


def load_dm_sorted(zpath, sort_key):
    dm_path = extract_zip(zpath, "dm.sas7bdat")
    dm = pd.read_sas(dm_path, encoding="latin1")
    return dm.sort_values(sort_key).reset_index(drop=True)


def load_ds(zpath):
    ds_path = extract_zip(zpath, "ds.sas7bdat")
    return pd.read_sas(ds_path, encoding="latin1")


def build_outcomes_per_patient(ds, id_col):
    """Group ds by patient ID, extract death/progression/off_reason."""
    out = {}
    for usubjid, group in ds.groupby(id_col):
        codes = [str(c).strip() for c in group["DSDECOD"].dropna()]
        days = [d for d in group.get("DSSTDY", pd.Series([])) if pd.notna(d)] if "DSSTDY" in group.columns else []
        rec = {
            "death": False, "death_day": None, "death_cause": None,
            "progression": False, "progression_day": None,
            "off_treatment_reason": None, "follow_up_days": None,
        }
        # Death detection
        for code, d in zip(codes, list(group.get("DSSTDY", [None] * len(codes)))):
            if code in DEATH_CODES:
                rec["death"] = True
                if pd.notna(d) and (rec["death_day"] is None or d < rec["death_day"]):
                    rec["death_day"] = int(d)
        # Progression detection
        for code, d in zip(codes, list(group.get("DSSTDY", [None] * len(codes)))):
            if code in PROGRESSION_CODES:
                rec["progression"] = True
                if pd.notna(d) and (rec["progression_day"] is None or d < rec["progression_day"]):
                    rec["progression_day"] = int(d)
        # Off-treatment reason: priority is DEATH > PROGRESSION > AE > etc.
        for priority_code in ["DEATH", "DEAD", "DISEASE PROGRESSION", "PROGRESSION",
                              "ADVERSE EVENT", "SUBJECT'S REQUEST",
                              "LOST TO FOLLOW-UP", "OTHER", "COMPLETED"]:
            if priority_code in codes:
                rec["off_treatment_reason"] = OFF_REASON_MAP.get(priority_code, "other")
                break
        out[usubjid] = rec
    return out


def patch_jsonl(trial, in_path, out_path, pid_to_usubjid, outcomes_map, baseline_patcher=None):
    n_patched = 0
    n_no_outcome = 0
    with open(in_path, encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            p = json.loads(line)
            # Recover original int pid from "TRIAL_<int>" prefix
            int_pid = int(p["patient_id"].split("_", 1)[1])
            usubjid = pid_to_usubjid.get(int_pid)

            if usubjid and usubjid in outcomes_map:
                new_out = outcomes_map[usubjid].copy()
                # Preserve follow_up_days from existing if not derived
                if new_out.get("follow_up_days") is None:
                    new_out["follow_up_days"] = p["outcomes"].get("follow_up_days")
                p["outcomes"] = new_out
                # Stamp the actual USUBJID into _raw for future audit
                p["_raw"].setdefault(trial, {})["usubjid"] = usubjid
                n_patched += 1
            else:
                n_no_outcome += 1

            if baseline_patcher is not None:
                p = baseline_patcher(p, int_pid, usubjid)

            fout.write(json.dumps(p, ensure_ascii=False) + "\n")
    return n_patched, n_no_outcome


def patch_prostate_baseline(p, int_pid, usubjid):
    """PROSTATE baseline source jsonl is flat (AGE, BMI, BSA, height, weight, performance_status, ...)
    re-pull from source jsonl by int_pid (which == jsonl line idx)."""
    # We don't re-load source here; instead trust that the caller loads source baseline elsewhere.
    return p  # placeholder; we'll do this in a separate pass


def main():
    # ====================== COLO ======================
    print("=" * 60)
    print("COLO outcome patching")
    print("=" * 60)
    colo_zip = r"data/pds_raw/COLO/AllProvidedFiles_131/Sanofi_AVE0005_EFC10262_data_files_and_discriptors.zip"
    colo_dm = load_dm_sorted(colo_zip, "RSUBJID")
    colo_pid_to_subj = {i: str(rsubj.strip()) for i, rsubj in enumerate(colo_dm["RSUBJID"])}
    print(f"  COLO DM: {len(colo_dm)} patients")

    colo_ds = load_ds(colo_zip)
    colo_outcomes = build_outcomes_per_patient(colo_ds, "RSUBJID")
    print(f"  COLO ds: {len(colo_ds)} disposition events")
    print(f"  COLO outcomes derived: {len(colo_outcomes)} patients")

    n_dead = sum(1 for o in colo_outcomes.values() if o["death"])
    n_prog = sum(1 for o in colo_outcomes.values() if o["progression"])
    print(f"  COLO patients with death=True: {n_dead}")
    print(f"  COLO patients with progression=True: {n_prog}")

    in_path = DATA / "COLO_unified.jsonl"
    out_path = DATA / "COLO_unified.jsonl.tmp"
    n_patched, n_missing = patch_jsonl("COLO", in_path, out_path, colo_pid_to_subj, colo_outcomes)
    os.replace(out_path, in_path)
    print(f"  COLO patched: {n_patched} / no_outcome: {n_missing}")
    print()

    # ====================== PROSTATE ======================
    print("=" * 60)
    print("PROSTATE outcome patching")
    print("=" * 60)
    pros_zip = r"data/pds_raw/PROSTATE/Sanofi Data Tropic.zip"
    pros_dm = load_dm_sorted(pros_zip, "USUBJID")
    pros_pid_to_subj = {i: str(usub.strip()) for i, usub in enumerate(pros_dm["USUBJID"])}
    print(f"  PROSTATE DM: {len(pros_dm)} patients")

    pros_ds = load_ds(pros_zip)
    pros_outcomes = build_outcomes_per_patient(pros_ds, "USUBJID")
    print(f"  PROSTATE ds: {len(pros_ds)} disposition events")
    print(f"  PROSTATE outcomes derived: {len(pros_outcomes)} patients")

    n_dead = sum(1 for o in pros_outcomes.values() if o["death"])
    n_prog = sum(1 for o in pros_outcomes.values() if o["progression"])
    print(f"  PROSTATE patients with death=True: {n_dead}")
    print(f"  PROSTATE patients with progression=True: {n_prog}")

    # PROSTATE baseline patch: re-load source jsonl, build pid -> baseline dict
    src_jsonl = r"data/pds_raw/PROSTATE/gpt analyse/tropic_patients_rq1.fixed.v1.jsonl"
    pros_src_baseline = {}
    with open(src_jsonl) as f:
        for line in f:
            sp = json.loads(line)
            pros_src_baseline[sp["patient_id"]] = sp.get("baseline", {}) if isinstance(sp.get("baseline"), dict) else {}

    def patch_pros_baseline(p, int_pid, usubjid):
        src_bl = pros_src_baseline.get(int_pid, {})
        # source baseline is flat: keys like AGE, BMI, BSA, height, weight, performance_status, diagnosis_days
        new_bl = {}
        if src_bl.get("AGE") is not None: new_bl["age"] = int(src_bl["AGE"])
        new_bl["sex"] = "M"  # all mCRPC
        if src_bl.get("performance_status") is not None: new_bl["ecog"] = int(src_bl["performance_status"])
        if src_bl.get("BMI") is not None: new_bl["bmi"] = float(src_bl["BMI"])
        if src_bl.get("BSA") is not None: new_bl["bsa"] = float(src_bl["BSA"])
        if src_bl.get("weight") is not None: new_bl["weight_kg"] = float(src_bl["weight"])
        if src_bl.get("diagnosis_days") is not None:
            new_bl["days_since_diagnosis"] = int(src_bl["diagnosis_days"])
        p["baseline"] = new_bl
        return p

    in_path = DATA / "PROSTATE_unified.jsonl"
    out_path = DATA / "PROSTATE_unified.jsonl.tmp"
    n_patched, n_missing = patch_jsonl("PROSTATE", in_path, out_path,
                                       pros_pid_to_subj, pros_outcomes,
                                       baseline_patcher=patch_pros_baseline)
    os.replace(out_path, in_path)
    print(f"  PROSTATE patched: {n_patched} / no_outcome: {n_missing}")


if __name__ == "__main__":
    main()
