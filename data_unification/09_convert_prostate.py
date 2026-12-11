"""
P1/W2/(b.5): Convert PROSTATE (NCT00417079 / TROPIC) to unified schema.

Source: PROSTATE/gpt analyse/tropic_patients_rq1.fixed.v1.jsonl
        + tropic_ae_vocab_top50.json (id_str -> term)
        + tropic_conmed_vocab_top120.json (id_str -> term)
Output: data/PROSTATE_unified.jsonl

Single arm (MITOXANTRONE/PREDNISONE control) per PDS data sharing.
"""
import json, statistics as st
from pathlib import Path
from collections import defaultdict, Counter
import pandas as pd

SRC_DIR = Path(r"data/pds_raw/PROSTATE/gpt analyse")
SRC_JSONL = SRC_DIR / "tropic_patients_rq1.fixed.v1.jsonl"
OUT_DIR = Path(r"data")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "PROSTATE_unified.jsonl"

UNI_DIR = Path(r"data_unification/outputs")
AE_TO_SOC = pd.read_csv(UNI_DIR / "ae_to_soc.csv").set_index("term_norm")["soc"].to_dict()
CONMED_TO_ATC = pd.read_csv(UNI_DIR / "conmed_to_atc.csv").set_index("drug")["atc_l1"].to_dict()

# TROPIC vocabs are {"0": "FATIGUE", "1": "NAUSEA", ...} format
ae_vocab_raw = json.load(open(SRC_DIR / "tropic_ae_vocab_top50.json"))
AE_ID2TERM = {int(k): v for k, v in ae_vocab_raw.items()}
cm_vocab_raw = json.load(open(SRC_DIR / "tropic_conmed_vocab_top120.json"))
CM_ID2DRUG = {int(k): v for k, v in cm_vocab_raw.items()}

# TROPIC mitoxantrone control arm regimen (q3w cycle):
MITOX_REGIMEN = [
    {"drug": "MITOXANTRONE", "dose_value": 12.0, "dose_unit": "mg/m2", "route": "IV", "is_protocol_treatment": True, "regimen_label": "MITOXANTRONE"},
    {"drug": "PREDNISONE",   "dose_value": 10.0, "dose_unit": "mg",    "route": "PO", "is_protocol_treatment": True, "regimen_label": "PREDNISONE_DAILY"},
]


def map_ae(term):
    norm = (term or "").strip().upper()
    return norm, AE_TO_SOC.get(norm, "OTH")


def extract_baseline(d):
    bl = d.get("baseline", {})
    num = bl.get("num", {}) if isinstance(bl, dict) else {}
    miss = bl.get("missing", {}) if isinstance(bl, dict) else {}
    out = {}
    if num.get("age_num") is not None and not miss.get("age_num"):
        out["age"] = int(num["age_num"])
    out["sex"] = "M"  # TROPIC = mCRPC, all male
    if num.get("ecog_num") is not None and not miss.get("ecog_num"):
        out["ecog"] = int(num["ecog_num"])
    # PROSTATE-specific
    for k in ("psa_num", "psa_baseline"):
        if num.get(k) is not None and not miss.get(k):
            out["psa_baseline"] = float(num[k]); break
    if num.get("bone_metastases") is not None and not miss.get("bone_metastases"):
        out["bone_metastases"] = bool(num["bone_metastases"])
    return out


def extract_outcomes(d, max_day, eos_event):
    """
    PROSTATE outcomes: same as COLO — EOS stage is generic, not death/progression.
    W3 raw-SAS pull (ds.sas7bdat) needed for ground-truth outcomes.
    """
    return {
        "death": None, "death_day": None, "death_cause": None,
        "progression": None, "progression_day": None,
        "follow_up_days": max_day,
        "off_treatment_reason": "study_ended" if eos_event else None,
    }


def convert_one_patient(d):
    pid = d["patient_id"]
    events = d.get("event_stream", []) or []

    visits_raw = sorted([e for e in events if e.get("type") == "VISIT"], key=lambda x: x["t"])
    conmeds = sorted([e for e in events if e.get("type") == "CONMED"], key=lambda x: x["t"])
    aes = sorted([e for e in events if e.get("type") == "AE"], key=lambda x: x["t"])
    eos_evs = [e for e in events if e.get("type") == "EOS"]
    eos_event = eos_evs[0] if eos_evs else None

    visit_days = [v["t"] for v in visits_raw]

    def assign_to_visit(day):
        if not visit_days: return None
        for i, vd in enumerate(visit_days):
            next_vd = visit_days[i + 1] if i + 1 < len(visit_days) else vd + 21  # 21-day cycle
            if vd - 1 <= day < next_vd:
                return i
        return None

    visit_aes = defaultdict(list); visit_cms = defaultdict(list)
    orphan_aes, orphan_cms = [], []
    for e in aes:
        idx = assign_to_visit(e.get("t"))
        (visit_aes[idx] if idx is not None else orphan_aes).append(e) if idx is not None else None
        if idx is None: orphan_aes.append(e)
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
                    "grade": None, "serious": False, "action_taken": None,
                    "start_day": int(e["t"]), "end_day": None,
                })
        cm_list = []
        for e in visit_cms.get(i, []):
            drug = CM_ID2DRUG.get(int(e["subtype"]), "")
            if drug:
                drug_u = drug.strip().upper()
                cm_list.append({
                    "drug": drug_u, "atc_l1": CONMED_TO_ATC.get(drug_u, "OTH"),
                    "dose_value": None, "dose_unit": None, "route": None, "indication": None,
                })
        treatments = [dict(t) for t in MITOX_REGIMEN]
        visits.append({
            "day_from_c1d1": int(v["t"]),
            "cycle_number": i + 1,
            "visit_type": "treatment",
            "treatments": treatments, "labs": [],
            "aes": ae_list, "conmeds": cm_list, "vitals": {},
        })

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
        "patient_id": f"PROSTATE_{pid}",
        "trial_label": "PROSTATE",
        "trial_id": "NCT00417079",
        "arm_id": int(d.get("arm_id", 0)),
        "arm_label": "MITOXANTRONE_PRED",
        "baseline": extract_baseline(d),
        "visits": visits,
        "outcomes": outcomes,
        "_raw": {"PROSTATE": {"trial_name": "TROPIC", "raw_armcd": "A", "raw_arm_text": "MITOXANTRONE/PREDNISONE"}},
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
                    err_counter[errs[0]] += 1; n_skipped += 1; continue
                fout.write(json.dumps(p, ensure_ascii=False) + "\n")
                n_written += 1
                arm_dist[p["arm_label"]] += 1
                visit_count.append(len(p["visits"]))
                ae_count.append(sum(len(v["aes"]) for v in p["visits"]))
                cm_count.append(sum(len(v["conmeds"]) for v in p["visits"]))
            except Exception as e:
                err_counter[f"exception:{type(e).__name__}"] += 1; n_skipped += 1

    print(f"=== PROSTATE conversion summary ===")
    print(f"Total: {n_total}, Written: {n_written}, Skipped: {n_skipped}")
    print(f"Errors: {dict(err_counter)}")
    print(f"Arm: {dict(arm_dist)}")
    if visit_count:
        print(f"Visits/patient:  mean={st.mean(visit_count):.1f}, median={st.median(visit_count):.0f}, max={max(visit_count)}")
        print(f"AEs/patient:     mean={st.mean(ae_count):.1f}, median={st.median(ae_count):.0f}, max={max(ae_count)}")
        print(f"Conmeds/patient: mean={st.mean(cm_count):.1f}, median={st.median(cm_count):.0f}, max={max(cm_count)}")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
