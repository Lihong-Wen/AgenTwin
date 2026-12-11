"""
P1/W2/(b.2): Convert BC2 (NCT00174655 / BIG2-98) to unified schema.

Source 1 (events + baseline + outcomes): processed_output_full/{patient}.json
Source 2 (arm_label / arm_id):           dualstream_ready_gpt/bc2_patients_{train,val,test}.jsonl
Output:                                  data/BC2_unified.jsonl

Schema reference: unified schema dimensions are listed in the appendix of the extended version ("Unified Schema Dimensions").
"""
import os, json
from pathlib import Path
from collections import defaultdict, Counter
import pandas as pd

BASE = r"data/pds_raw/BC2"
PROCESSED = Path(BASE) / "AllProvidedFiles_127" / "processed_output_full"
DUAL = Path(BASE) / "dualstream_ready_gpt"
OUT_DIR = Path(r"data")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "BC2_unified.jsonl"

UNI_DIR = Path(r"data_unification/outputs")
AE_TO_SOC = pd.read_csv(UNI_DIR / "ae_to_soc.csv").set_index("term_norm")["soc"].to_dict()
CONMED_TO_ATC = pd.read_csv(UNI_DIR / "conmed_to_atc.csv").set_index("drug")["atc_l1"].to_dict()


def load_arm_map() -> dict:
    """patient_id -> {'arm_id', 'arm_label'} from dualstream split files."""
    m = {}
    for split in ["train", "val", "test"]:
        f = DUAL / f"bc2_patients_{split}.jsonl"
        with open(f) as fh:
            for line in fh:
                p = json.loads(line)
                m[p["patient_id"]] = {"arm_id": int(p["arm_id"]), "arm_label": p["arm_label"], "split": split}
    return m


def norm_drug(name: str) -> str:
    if not isinstance(name, str): return ""
    return name.strip().upper()


def norm_route(r: str) -> str:
    if not isinstance(r, str): return None
    r = r.strip().lower()
    if "iv" in r or "intravein" in r or "intravenous" in r: return "IV"
    if r in ("po", "oral", "by mouth"): return "PO"
    if r == "sc" or "subcut" in r: return "SC"
    if r == "im" or "intramusc" in r: return "IM"
    if "topical" in r: return "topical"
    return "other"


def map_ae_term(term: str) -> tuple:
    """Return (term_norm, soc)."""
    norm = (term or "").strip().upper()
    return norm, AE_TO_SOC.get(norm, "OTH")


def map_conmed(drug: str) -> str:
    norm = norm_drug(drug)
    return CONMED_TO_ATC.get(norm, "OTH")


def categorize_yes_no(v) -> str:
    """Convert 'Positive'/'Negative'/'Yes'/'No'/None to pos|neg|unknown|null."""
    if v is None: return None
    s = str(v).strip().lower()
    if s in ("positive", "pos", "yes", "y", "1", "true"): return "pos"
    if s in ("negative", "neg", "no", "n", "0", "false"): return "neg"
    return "unknown"


def extract_baseline(d: dict) -> dict:
    bl = d.get("baseline_enriched", {})
    out = {}
    if bl.get("age") is not None:
        out["age"] = int(bl["age"])
    sex = bl.get("sex")
    if sex:
        s = str(sex).strip().lower()
        out["sex"] = "F" if s.startswith("f") else "M" if s.startswith("m") else "unknown"
    if bl.get("nodes_examined") is not None:
        out["nodes_examined"] = int(bl["nodes_examined"])
    if bl.get("nodes_positive") is not None:
        out["nodes_positive"] = int(bl["nodes_positive"])
    if bl.get("histology"):
        out["histology"] = bl["histology"]
    if bl.get("tumor_grade"):
        out["tumor_grade"] = bl["tumor_grade"]
    er = categorize_yes_no(bl.get("er_status"))
    if er: out["er"] = er
    pr = categorize_yes_no(bl.get("pr_status"))
    if pr: out["pr"] = pr
    # BC2 is HER2-unspecified (BIG 2-98 enrolled before HER2 routine status), don't fabricate
    return out


def extract_outcomes(d: dict, max_day: int) -> dict:
    o = d.get("outcomes", {}) or {}
    out = {
        "death": bool(o.get("os_event")),
        "death_day": int(o["os_day"]) if o.get("os_day") is not None else None,
        "death_cause": None,
        "dfs_event": bool(o.get("dfs_event")),
        "dfs_event_day": int(o["dfs_day"]) if o.get("dfs_day") is not None else None,
        "follow_up_days": int(o["last_followup_day"]) if o.get("last_followup_day") is not None else max_day,
        "off_treatment_reason": None,
    }
    return out


def convert_chemo_cycle_to_treatments(ev: dict) -> list:
    """Expand a chemo_cycle event into one treatments[] row per drug."""
    rows = []
    for dr in (ev.get("details", {}).get("drugs") or []):
        name = norm_drug(dr.get("name"))
        if not name:
            continue
        # Prefer planned dose (more standardized); fallback to actual
        dose_value = dr.get("planned_dose") if dr.get("planned_dose") is not None else dr.get("actual_dose")
        dose_unit = dr.get("planned_dose_unit") if dr.get("planned_dose") is not None else dr.get("actual_dose_unit")
        rows.append({
            "drug": name,
            "dose_value": float(dose_value) if dose_value is not None else None,
            "dose_unit": dose_unit if dose_unit else None,
            "route": norm_route(dr.get("route")),
            "is_protocol_treatment": True,
            "regimen_label": ev.get("details", {}).get("visit"),  # CHIMIO1, CHIMIO2... or CMF1...
        })
    return rows


def convert_ae(ev: dict) -> dict:
    det = ev.get("details", {}) or {}
    term, soc = map_ae_term(det.get("term"))
    grade = det.get("grade")
    return {
        "term": term,
        "term_raw": det.get("term"),
        "soc": soc,
        "grade": int(grade) if grade is not None else None,
        "serious": bool(det.get("serious")),
        "action_taken": det.get("action_med") if det.get("action_med") and det["action_med"].lower() != "none" else None,
        "start_day": int(ev["day"]) if ev.get("day") is not None else None,
        "end_day": None,
    }


def convert_conmed(ev: dict) -> dict:
    det = ev.get("details", {}) or {}
    name = norm_drug(det.get("drug_name"))
    dose_val = det.get("dose")
    try:
        dose_val_f = float(dose_val) if dose_val not in (None, "") else None
    except (ValueError, TypeError):
        dose_val_f = None
    return {
        "drug": name,
        "atc_l1": map_conmed(name),
        "dose_value": dose_val_f,
        "dose_unit": det.get("dose_unit") if det.get("dose_unit") else None,
        "route": norm_route(det.get("route")),
        "indication": det.get("indication") if det.get("indication") else None,
    }


def group_into_visits(events: list) -> list:
    """
    Visit grouping rule (BC2):
    - Each chemo_cycle event = one treatment visit.
    - All conmed/ae events on the same day OR within (-1, +20) day window of a chemo_cycle
      are attached to that cycle visit.
    - AE/conmed events outside any cycle window become standalone visits (visit_type=safety_followup).
    - Surgery events are baseline visits (visit_type=baseline).
    - Censor / dfs_event / death events are NOT included in visits[]; consumed in outcomes.
    """
    def has_day(e): return e.get("day") is not None
    cycles = sorted([e for e in events if e.get("type") == "chemo_cycle" and has_day(e)], key=lambda x: x["day"])
    surgeries = sorted([e for e in events if e.get("type") == "surgery" and has_day(e)], key=lambda x: x["day"])
    aes = sorted([e for e in events if e.get("type") == "ae" and has_day(e)], key=lambda x: x["day"])
    cms = sorted([e for e in events if e.get("type") == "conmed" and has_day(e)], key=lambda x: x["day"])

    # Map each AE/conmed event to nearest cycle visit (within window)
    cycle_starts = [c["day"] for c in cycles]

    def assign_to_cycle(day):
        if day is None: return None
        for i, cs in enumerate(cycle_starts):
            next_cs = cycle_starts[i + 1] if i + 1 < len(cycle_starts) else cs + 21  # default cycle len
            if cs - 1 <= day < next_cs:
                return i
        return None  # outside all cycles

    cycle_attached_aes = defaultdict(list)
    cycle_attached_cms = defaultdict(list)
    orphan_aes, orphan_cms = [], []
    for e in aes:
        idx = assign_to_cycle(e.get("day"))
        if idx is not None:
            cycle_attached_aes[idx].append(e)
        else:
            orphan_aes.append(e)
    for e in cms:
        idx = assign_to_cycle(e.get("day"))
        if idx is not None:
            cycle_attached_cms[idx].append(e)
        else:
            orphan_cms.append(e)

    visits = []
    # baseline: surgery visits
    for s in surgeries:
        visits.append({
            "day_from_c1d1": int(s["day"]),
            "cycle_number": None,
            "visit_type": "baseline",
            "treatments": [],
            "labs": [],
            "aes": [],
            "conmeds": [],
            "vitals": {},
            "_baseline_surgery": s.get("details", {}).get("procedure"),
        })
    # cycle visits
    for i, c in enumerate(cycles):
        visits.append({
            "day_from_c1d1": int(c["day"]),
            "cycle_number": (c.get("details") or {}).get("cycle_no") or (i + 1),
            "visit_type": "treatment",
            "treatments": convert_chemo_cycle_to_treatments(c),
            "labs": [],
            "aes": [convert_ae(e) for e in cycle_attached_aes.get(i, [])],
            "conmeds": [convert_conmed(e) for e in cycle_attached_cms.get(i, [])],
            "vitals": {},
            "_regimen_visit": (c.get("details") or {}).get("visit"),
        })
    # orphan AE/conmed events: bucket by day
    orphan_days = sorted(set([e.get("day") for e in orphan_aes + orphan_cms if e.get("day") is not None]))
    for day in orphan_days:
        day_aes = [convert_ae(e) for e in orphan_aes if e.get("day") == day]
        day_cms = [convert_conmed(e) for e in orphan_cms if e.get("day") == day]
        visits.append({
            "day_from_c1d1": int(day),
            "cycle_number": None,
            "visit_type": "safety_followup",
            "treatments": [],
            "labs": [],
            "aes": day_aes,
            "conmeds": day_cms,
            "vitals": {},
        })

    # sort by day, assign visit_idx & delta_days_from_prev
    visits.sort(key=lambda v: v["day_from_c1d1"])
    prev_day = None
    for i, v in enumerate(visits):
        v["visit_idx"] = i
        v["delta_days_from_prev"] = (v["day_from_c1d1"] - prev_day) if prev_day is not None else 0
        prev_day = v["day_from_c1d1"]
    return visits


def convert_one_patient(d: dict, arm_info: dict) -> dict:
    pid = d["patient_id"]
    events = d.get("events_enriched", []) or []
    visits = group_into_visits(events)
    # last day for fallback follow-up
    max_day = max([v["day_from_c1d1"] for v in visits], default=0)

    # Trial-specific raw fields
    raw = {"BC2": {}}
    bl = d.get("baseline_enriched", {})
    if bl.get("_raw_diag2"): raw["BC2"]["raw_diag2_present"] = True
    if d.get("trial_name"): raw["BC2"]["trial_name"] = d["trial_name"]
    raw["BC2"]["dualstream_split"] = arm_info.get("split")

    return {
        "patient_id": f"BC2_{pid}",
        "trial_label": "BC2",
        "trial_id": "NCT00174655",
        "arm_id": arm_info["arm_id"],
        "arm_label": arm_info["arm_label"],
        "baseline": extract_baseline(d),
        "visits": visits,
        "outcomes": extract_outcomes(d, max_day),
        "_raw": raw,
    }


def validate(p: dict) -> list:
    """Return list of validation error strings; empty = OK."""
    errs = []
    if not p["visits"]:
        errs.append("V2: no visits")
    days = [v["day_from_c1d1"] for v in p["visits"]]
    if days != sorted(days):
        errs.append("V2: visits not sorted by day")
    valid_socs = set(AE_TO_SOC.values()) | {"OTH"}
    for v in p["visits"]:
        for ae in v["aes"]:
            if ae["soc"] not in valid_socs:
                errs.append(f"V4: bad SOC {ae['soc']}")
                break
    if p["outcomes"]["death"] and p["outcomes"]["death_day"] is None:
        errs.append("V7: death=True but death_day=null")
    if p["outcomes"]["dfs_event"] and p["trial_label"] not in ("BC2", "BC3"):
        errs.append("V8: dfs_event on non-breast trial")
    return errs


def main():
    arm_map = load_arm_map()
    print(f"Loaded {len(arm_map)} patients with arm info from dualstream")

    n_total = 0
    n_written = 0
    n_skipped = 0
    err_counter = Counter()
    arm_dist = Counter()
    visit_count = []
    ae_count = []
    conmed_count = []

    with open(OUT_PATH, "w", encoding="utf-8") as fout:
        for f in sorted(os.listdir(PROCESSED)):
            if not f.endswith(".json"):
                continue
            n_total += 1
            d = json.load(open(PROCESSED / f, encoding="utf-8"))
            pid = d["patient_id"]
            if pid not in arm_map:
                n_skipped += 1
                err_counter["no_arm_info"] += 1
                continue
            patient = convert_one_patient(d, arm_map[pid])
            errs = validate(patient)
            if errs:
                err_counter[errs[0]] += 1
                n_skipped += 1
                continue
            fout.write(json.dumps(patient, ensure_ascii=False) + "\n")
            n_written += 1
            arm_dist[patient["arm_label"]] += 1
            visit_count.append(len(patient["visits"]))
            ae_count.append(sum(len(v["aes"]) for v in patient["visits"]))
            conmed_count.append(sum(len(v["conmeds"]) for v in patient["visits"]))

    import statistics as st
    print()
    print(f"=== BC2 conversion summary ===")
    print(f"Total processed_output_full files: {n_total}")
    print(f"Written: {n_written}")
    print(f"Skipped: {n_skipped}")
    print(f"Errors: {dict(err_counter)}")
    print(f"Arm distribution: {dict(arm_dist)}")
    if visit_count:
        print(f"Visits per patient: mean={st.mean(visit_count):.1f}, median={st.median(visit_count):.0f}, max={max(visit_count)}")
        print(f"AEs per patient:    mean={st.mean(ae_count):.1f}, median={st.median(ae_count):.0f}, max={max(ae_count)}")
        print(f"Conmeds per patient: mean={st.mean(conmed_count):.1f}, median={st.median(conmed_count):.0f}, max={max(conmed_count)}")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
