"""
P1/W2/(b.4): Convert COLO (NCT00561470 / VELOUR) to unified schema.

Source: efc10262_patients_rq1.fixed.v1.jsonl
        + ae_vocab.json (id->term inverted)
        + conmed_vocab.json (id->term inverted)
Output: data/COLO_unified.jsonl

Special handling:
- event_stream uses int subtype IDs; we invert vocab to recover term/drug names
- No explicit chemo_cycle events; treatment is implicit (FOLFIRI + placebo each VISIT)
- Single arm in PDS data: Placebo + FOLFIRI (control)
"""
import json, statistics as st
from pathlib import Path
from collections import defaultdict, Counter
import pandas as pd

SRC_DIR = Path(r"data/pds_raw/COLO")
SRC_JSONL = SRC_DIR / "efc10262_patients_rq1.fixed.v1.jsonl"
OUT_DIR = Path(r"data")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "COLO_unified.jsonl"

UNI_DIR = Path(r"data_unification/outputs")
AE_TO_SOC = pd.read_csv(UNI_DIR / "ae_to_soc.csv").set_index("term_norm")["soc"].to_dict()
CONMED_TO_ATC = pd.read_csv(UNI_DIR / "conmed_to_atc.csv").set_index("drug")["atc_l1"].to_dict()

# Invert vocabs: id -> term
ae_vocab_raw = json.load(open(SRC_DIR / "ae_vocab.json"))
AE_ID2TERM = {int(v): k for k, v in ae_vocab_raw.items()} if isinstance(ae_vocab_raw, dict) else {i: t for i, t in enumerate(ae_vocab_raw)}
conmed_vocab_raw = json.load(open(SRC_DIR / "conmed_vocab.json"))
CM_ID2DRUG = {int(v): k for k, v in conmed_vocab_raw.items()} if isinstance(conmed_vocab_raw, dict) else {i: t for i, t in enumerate(conmed_vocab_raw)}

# FOLFIRI regimen template (placebo arm = no aflibercept/placebo separately, just the FOLFIRI)
# Per VELOUR protocol: LV 400 mg/m2 + irinotecan 180 mg/m2 + bolus 5-FU 400 + cont 5-FU 2400/46h
FOLFIRI_REGIMEN = [
    {"drug": "LEUCOVORIN", "dose_value": 400.0, "dose_unit": "mg/m2", "route": "IV", "is_protocol_treatment": True, "regimen_label": "FOLFIRI"},
    {"drug": "IRINOTECAN", "dose_value": 180.0, "dose_unit": "mg/m2", "route": "IV", "is_protocol_treatment": True, "regimen_label": "FOLFIRI"},
    {"drug": "FLUOROURACIL", "dose_value": 400.0, "dose_unit": "mg/m2", "route": "IV", "is_protocol_treatment": True, "regimen_label": "FOLFIRI"},
    {"drug": "FLUOROURACIL", "dose_value": 2400.0, "dose_unit": "mg/m2", "route": "IV", "is_protocol_treatment": True, "regimen_label": "FOLFIRI_INFUSION"},
    # placebo IV component (per protocol, placebo is given as 1h IV before FOLFIRI)
    {"drug": "PLACEBO", "dose_value": None, "dose_unit": None, "route": "IV", "is_protocol_treatment": True, "regimen_label": "PLACEBO_PRE_FOLFIRI"},
]


def map_ae(term):
    norm = (term or "").strip().upper()
    return norm, AE_TO_SOC.get(norm, "OTH")


def extract_baseline(d):
    bl = d.get("baseline", {})
    num = bl.get("num", {})
    miss = bl.get("missing", {})
    out = {}
    if num.get("age_num") is not None and not miss.get("age_num"):
        out["age"] = int(num["age_num"])
    if num.get("sex_female") is not None and not miss.get("sex_female"):
        out["sex"] = "F" if num["sex_female"] >= 0.5 else "M"
    if num.get("ecog_num") is not None and not miss.get("ecog_num"):
        out["ecog"] = int(num["ecog_num"])
    # COLO-specific
    if num.get("prior_bevacizumab") is not None and not miss.get("prior_bevacizumab"):
        out["prior_bevacizumab"] = bool(num["prior_bevacizumab"])
    return out


def extract_outcomes(d, max_day, eos_event):
    """
    COLO outcomes: EOS stage 2 is a generic 'study ended' marker for all patients,
    NOT a death indicator. We mark death/progression as unknown here; W3 raw-SAS
    pull (ds.sas7bdat with DSDECOD) will populate ground-truth outcomes.
    """
    out = {
        "death": None,                    # unknown until raw SAS pull
        "death_day": None,
        "death_cause": None,
        "progression": None,              # unknown until raw SAS pull
        "progression_day": None,
        "follow_up_days": max_day,
        "off_treatment_reason": "study_ended" if eos_event else None,
    }
    return out


def convert_one_patient(d):
    pid = d["patient_id"]
    events = d.get("event_stream", []) or []

    visits_raw = [e for e in events if e.get("type") == "VISIT"]
    conmeds = [e for e in events if e.get("type") == "CONMED"]
    aes = [e for e in events if e.get("type") == "AE"]
    eos_evs = [e for e in events if e.get("type") == "EOS"]
    eos_event = eos_evs[0] if eos_evs else None

    # Sort
    visits_raw.sort(key=lambda x: x["t"])
    conmeds.sort(key=lambda x: x["t"])
    aes.sort(key=lambda x: x["t"])

    # Assign each AE/conmed to nearest VISIT (within window)
    visit_days = [v["t"] for v in visits_raw]

    def assign_to_visit(day):
        if not visit_days: return None
        for i, vd in enumerate(visit_days):
            next_vd = visit_days[i + 1] if i + 1 < len(visit_days) else vd + 14
            if vd - 1 <= day < next_vd:
                return i
        return None

    visit_aes = defaultdict(list)
    visit_cms = defaultdict(list)
    orphan_aes, orphan_cms = [], []
    for e in aes:
        idx = assign_to_visit(e.get("t"))
        if idx is not None: visit_aes[idx].append(e)
        else: orphan_aes.append(e)
    for e in conmeds:
        idx = assign_to_visit(e.get("t"))
        if idx is not None: visit_cms[idx].append(e)
        else: orphan_cms.append(e)

    visits = []
    for i, v in enumerate(visits_raw):
        ae_list = []
        for e in visit_aes.get(i, []):
            term = AE_ID2TERM.get(int(e["subtype"]))
            if term:
                norm, soc = map_ae(term)
                ae_list.append({
                    "term": norm, "term_raw": term, "soc": soc,
                    "grade": None,  # COLO event_stream doesn't carry grade
                    "serious": False, "action_taken": None,
                    "start_day": int(e["t"]), "end_day": None,
                })
        cm_list = []
        for e in visit_cms.get(i, []):
            drug = CM_ID2DRUG.get(int(e["subtype"]), "")
            if drug:
                drug_u = drug.strip().upper()
                cm_list.append({
                    "drug": drug_u,
                    "atc_l1": CONMED_TO_ATC.get(drug_u, "OTH"),
                    "dose_value": None, "dose_unit": None, "route": None, "indication": None,
                })

        # Treatment: VISIT type subtype 0 = treatment day (FOLFIRI dose)
        # Other VISIT subtypes might be follow-up; treat conservatively: include FOLFIRI on every visit
        is_treatment_visit = True  # assumption; COLO doesn't distinguish in this format
        treatments = [dict(t) for t in FOLFIRI_REGIMEN] if is_treatment_visit else []

        visits.append({
            "day_from_c1d1": int(v["t"]),
            "cycle_number": i + 1,
            "visit_type": "treatment",
            "treatments": treatments,
            "labs": [],
            "aes": ae_list,
            "conmeds": cm_list,
            "vitals": {},
        })

    # Orphan AE/conmed -> safety_followup visits
    orphan_days = sorted(set([e.get("t") for e in orphan_aes + orphan_cms if e.get("t") is not None]))
    for day in orphan_days:
        ae_list = []
        for e in orphan_aes:
            if e.get("t") != day: continue
            term = AE_ID2TERM.get(int(e["subtype"]))
            if term:
                norm, soc = map_ae(term)
                ae_list.append({
                    "term": norm, "term_raw": term, "soc": soc,
                    "grade": None, "serious": False, "action_taken": None,
                    "start_day": int(day), "end_day": None,
                })
        cm_list = []
        for e in orphan_cms:
            if e.get("t") != day: continue
            drug = CM_ID2DRUG.get(int(e["subtype"]), "")
            if drug:
                drug_u = drug.strip().upper()
                cm_list.append({
                    "drug": drug_u, "atc_l1": CONMED_TO_ATC.get(drug_u, "OTH"),
                    "dose_value": None, "dose_unit": None, "route": None, "indication": None,
                })
        visits.append({
            "day_from_c1d1": int(day),
            "cycle_number": None, "visit_type": "safety_followup",
            "treatments": [], "labs": [], "aes": ae_list, "conmeds": cm_list, "vitals": {},
        })

    visits.sort(key=lambda v: v["day_from_c1d1"])
    prev_day = None
    for i, v in enumerate(visits):
        v["visit_idx"] = i
        v["delta_days_from_prev"] = (v["day_from_c1d1"] - prev_day) if prev_day is not None else 0
        prev_day = v["day_from_c1d1"]

    max_day = visits[-1]["day_from_c1d1"] if visits else 0
    outcomes = extract_outcomes(d, max_day, eos_event)

    return {
        "patient_id": f"COLO_{pid}",
        "trial_label": "COLO",
        "trial_id": "NCT00561470",
        "arm_id": int(d.get("arm_id", 0)),
        "arm_label": "PLACEBO_FOLFIRI",
        "baseline": extract_baseline(d),
        "visits": visits,
        "outcomes": outcomes,
        "_raw": {"COLO": {"trial_name": "VELOUR", "raw_arm_mapping_label": "Placebo+FOLFIRI"}},
    }


def validate(p):
    errs = []
    if not p["visits"]: errs.append("V2: no visits")
    days = [v["day_from_c1d1"] for v in p["visits"]]
    if days != sorted(days): errs.append("V2: visits not sorted")
    valid_socs = set(AE_TO_SOC.values()) | {"OTH"}
    for v in p["visits"]:
        for ae in v["aes"]:
            if ae["soc"] not in valid_socs:
                errs.append(f"V4: bad SOC {ae['soc']}"); break
    if p["outcomes"]["death"] and p["outcomes"]["death_day"] is None:
        errs.append("V7: death=True but death_day=null")
    if p["outcomes"]["progression"] and p["trial_label"] not in ("COLO", "PROSTATE"):
        errs.append("V9: progression on non-mCRC/mCRPC trial")
    return errs


def main():
    n_total = n_written = n_skipped = 0
    err_counter = Counter(); arm_dist = Counter()
    visit_count, ae_count, cm_count = [], [], []

    with open(OUT_PATH, "w", encoding="utf-8") as fout, open(SRC_JSONL) as fin:
        for line in fin:
            n_total += 1
            try:
                d = json.loads(line)
                p = convert_one_patient(d)
                errs = validate(p)
                if errs:
                    err_counter[errs[0]] += 1
                    n_skipped += 1
                    continue
                fout.write(json.dumps(p, ensure_ascii=False) + "\n")
                n_written += 1
                arm_dist[p["arm_label"]] += 1
                visit_count.append(len(p["visits"]))
                ae_count.append(sum(len(v["aes"]) for v in p["visits"]))
                cm_count.append(sum(len(v["conmeds"]) for v in p["visits"]))
            except Exception as e:
                err_counter[f"exception:{type(e).__name__}"] += 1
                n_skipped += 1

    print(f"=== COLO conversion summary ===")
    print(f"Total: {n_total}, Written: {n_written}, Skipped: {n_skipped}")
    print(f"Errors: {dict(err_counter)}")
    print(f"Arm distribution: {dict(arm_dist)}")
    if visit_count:
        print(f"Visits/patient:  mean={st.mean(visit_count):.1f}, median={st.median(visit_count):.0f}, max={max(visit_count)}")
        print(f"AEs/patient:     mean={st.mean(ae_count):.1f}, median={st.median(ae_count):.0f}, max={max(ae_count)}")
        print(f"Conmeds/patient: mean={st.mean(cm_count):.1f}, median={st.median(cm_count):.0f}, max={max(cm_count)}")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
