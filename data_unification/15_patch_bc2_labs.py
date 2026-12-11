"""
P1/W3/(d): Patch BC2 unified.jsonl labs[] from raw lab.sas7bdat.

Mapping recovery:
- jsonl patient_id "BC2_<id>" maps directly to RSUBJID via the original numeric id
  (BC2 patient_id in dualstream is already the trial-internal subject identifier
  matching RSUBJID, e.g., "000999001").

CTCAE grading: simplified absolute/ULN-relative thresholds.
"""
import json, os
from pathlib import Path
from collections import defaultdict
import pandas as pd

DATA = Path(r"data")
LAB_PATH = r"data/pds_raw/BC2/AllProvidedFiles_127/sanofi_XRP6976_RP56976_PR-315/lab.sas7bdat"

# Canonical mapping: LTEST -> canonical name + ULN default + grading scheme
LAB_CANONICAL = {
    "Hemoglobin":           {"name": "HGB",   "unit": "g/dL",   "scheme": "hgb"},
    "Platelets":            {"name": "PLT",   "unit": "1e9/L",  "scheme": "plt"},
    "Neutrophils":          {"name": "ANC",   "unit": "1e9/L",  "scheme": "anc"},
    "White Blood Cells":    {"name": "WBC",   "unit": "1e9/L",  "scheme": "wbc"},
    "ASAT (SGOT)":          {"name": "AST",   "unit": "U/L",    "scheme": "uln_liver", "default_uln": 40},
    "ALAT (SGPT)":          {"name": "ALT",   "unit": "U/L",    "scheme": "uln_liver", "default_uln": 40},
    "Alkaline Phosphatase": {"name": "ALK",   "unit": "U/L",    "scheme": "uln_liver", "default_uln": 130},
    "Total Bilirubin":      {"name": "BILI",  "unit": "mg/dL",  "scheme": "uln_bili",  "default_uln": 1.2},
    "Creatinine":           {"name": "CREAT", "unit": "mg/dL",  "scheme": "uln_creat", "default_uln": 1.2},
}


def grade(scheme, value, uln):
    if value is None or pd.isna(value): return None
    v = float(value)
    if scheme == "anc":
        if v >= 2.0: return 0
        if v >= 1.5: return 1
        if v >= 1.0: return 2
        if v >= 0.5: return 3
        return 4
    if scheme == "hgb":
        if v >= 10.0: return 0
        if v >= 8.0:  return 1
        if v >= 6.5:  return 2
        if v >= 5.0:  return 3
        return 4
    if scheme == "plt":
        if v >= 75.0:  return 0
        if v >= 50.0:  return 1
        if v >= 25.0:  return 2
        if v >= 10.0:  return 3
        return 4
    if scheme == "wbc":
        if v >= 3.0: return 0
        if v >= 2.0: return 1
        if v >= 1.0: return 2
        if v >= 0.5: return 3
        return 4
    if scheme == "uln_liver":  # AST/ALT/ALK
        if not uln or pd.isna(uln): uln = 40
        ratio = v / uln
        if ratio <= 1.25: return 0
        if ratio <= 2.5:  return 1
        if ratio <= 5.0:  return 2
        if ratio <= 20.0: return 3
        return 4
    if scheme == "uln_bili":
        if not uln or pd.isna(uln): uln = 1.2
        ratio = v / uln
        if ratio <= 1.0: return 0
        if ratio <= 1.5: return 1
        if ratio <= 3.0: return 2
        if ratio <= 10.0: return 3
        return 4
    if scheme == "uln_creat":
        if not uln or pd.isna(uln): uln = 1.2
        ratio = v / uln
        if ratio <= 1.0: return 0
        if ratio <= 1.5: return 1
        if ratio <= 3.0: return 2
        if ratio <= 6.0: return 3
        return 4
    return None


def load_labs():
    """Build per-patient lab records: pid -> [{day, test, value, unit, grade, is_abnormal}, ...]"""
    print("  Reading lab.sas7bdat (35 MB, may take a moment)...")
    df = pd.read_sas(LAB_PATH, encoding="latin1")
    print(f"  Total rows: {len(df)}")

    df = df.dropna(subset=["RSUBJID", "LTEST", "SLVALUE", "D_LABSAM_DY"])
    df = df[df["LTEST"].isin(LAB_CANONICAL.keys())]
    print(f"  Filtered to canonical labs with valid value/day: {len(df)}")

    out = defaultdict(list)
    for _, r in df.iterrows():
        canon = LAB_CANONICAL[r["LTEST"]]
        scheme = canon["scheme"]
        uln = r.get("SUPVALUE") if pd.notna(r.get("SUPVALUE")) else canon.get("default_uln")
        g = grade(scheme, r["SLVALUE"], uln)
        is_abn = (g is not None and g >= 1) or (str(r.get("LTYPE", "")).strip() in ("H", "L"))
        rec = {
            "test": canon["name"],
            "value": float(r["SLVALUE"]),
            "unit": canon["unit"],
            "ctcae_grade": g,
            "is_abnormal": bool(is_abn),
            "_day": int(r["D_LABSAM_DY"]),
        }
        out[str(r["RSUBJID"]).strip()].append(rec)
    print(f"  Patients with at least 1 lab: {len(out)}")
    print(f"  Total lab records collected: {sum(len(v) for v in out.values())}")
    return out


def attach_labs_to_visits(visits, lab_records):
    """For each lab record, find the visit closest in time (within +/- 7 days) and attach.
       If no visit within window, create a new safety_followup visit."""
    if not lab_records: return visits
    visit_days = [v["day_from_c1d1"] for v in visits]
    if not visit_days: return visits

    orphan_buckets = defaultdict(list)
    for lab in lab_records:
        d = lab["_day"]
        # find closest visit within 7 days
        best_idx = None; best_dist = 999
        for i, vd in enumerate(visit_days):
            dist = abs(d - vd)
            if dist <= 7 and dist < best_dist:
                best_dist = dist; best_idx = i
        if best_idx is not None:
            v = visits[best_idx]
            v["labs"].append({k: lab[k] for k in ["test", "value", "unit", "ctcae_grade", "is_abnormal"]})
        else:
            orphan_buckets[d].append({k: lab[k] for k in ["test", "value", "unit", "ctcae_grade", "is_abnormal"]})

    # add orphan lab-only visits
    for day, labs in sorted(orphan_buckets.items()):
        visits.append({
            "day_from_c1d1": day,
            "cycle_number": None, "visit_type": "lab_only",
            "treatments": [], "labs": labs, "aes": [], "conmeds": [], "vitals": {},
        })
    visits.sort(key=lambda v: v["day_from_c1d1"])
    prev_day = None
    for i, v in enumerate(visits):
        v["visit_idx"] = i
        v["delta_days_from_prev"] = (v["day_from_c1d1"] - prev_day) if prev_day is not None else 0
        prev_day = v["day_from_c1d1"]
    return visits


def main():
    print("=" * 60)
    print("BC2 lab patching")
    print("=" * 60)
    lab_by_pid = load_labs()
    print()

    in_path = DATA / "BC2_unified.jsonl"
    out_path = DATA / "BC2_unified.jsonl.tmp"
    n_total = n_with_labs = total_lab_count = 0
    new_orphan_visits = 0

    with open(in_path, encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            n_total += 1
            p = json.loads(line)
            int_pid = p["patient_id"].split("_", 1)[1]  # "000999001"
            labs = lab_by_pid.get(int_pid, [])
            if labs:
                n_with_labs += 1
                pre_visits = len(p["visits"])
                p["visits"] = attach_labs_to_visits(p["visits"], labs)
                new_orphan_visits += len(p["visits"]) - pre_visits
                total_lab_count += sum(len(v["labs"]) for v in p["visits"])
            fout.write(json.dumps(p, ensure_ascii=False) + "\n")
    os.replace(out_path, in_path)

    print(f"=== BC2 lab patching summary ===")
    print(f"Total BC2 patients in jsonl: {n_total}")
    print(f"Patients receiving at least 1 lab record: {n_with_labs}")
    print(f"Total labs[] entries written: {total_lab_count}")
    print(f"New orphan lab-only visits added: {new_orphan_visits}")


if __name__ == "__main__":
    main()
