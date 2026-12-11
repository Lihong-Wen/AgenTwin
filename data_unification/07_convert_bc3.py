"""
P1/W2/(b.3): Convert BC3 (NCT00312208 / BCIRG 005 / TAX GMA 301) to unified schema.

Source: AllProvidedFiles_118/processed_output_bc3_full_events/{patient}.json
Output: data/BC3_unified.jsonl

Single arm (AC->T) per rand_treat. Conmed events already carry atc_code.
"""
import os, json, statistics as st
from pathlib import Path
from collections import defaultdict, Counter
import pandas as pd

SRC = Path(r"data/pds_raw/BC3/AllProvidedFiles_118/processed_output_bc3_full_events")
OUT_DIR = Path(r"data")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "BC3_unified.jsonl"

UNI_DIR = Path(r"data_unification/outputs")
AE_TO_SOC = pd.read_csv(UNI_DIR / "ae_to_soc.csv").set_index("term_norm")["soc"].to_dict()
CONMED_TO_ATC = pd.read_csv(UNI_DIR / "conmed_to_atc.csv").set_index("drug")["atc_l1"].to_dict()


def norm_drug(name):
    if not isinstance(name, str): return ""
    return name.strip().upper()


def norm_route(r):
    if not isinstance(r, str): return None
    s = r.strip().upper()
    if s in ("PO", "ORAL"): return "PO"
    if s in ("IV", "INTRAVENOUS", "INTRAVEINOUS"): return "IV"
    if s in ("SC", "SUBCUTANEOUS"): return "SC"
    if s == "IM": return "IM"
    if "TOPIC" in s: return "topical"
    return "other"


def map_ae_term(term):
    norm = (term or "").strip().upper()
    return norm, AE_TO_SOC.get(norm, "OTH")


def map_conmed(drug, atc_from_event=None):
    """Prefer ATC from event (BC3 has it); fallback to our mapping table."""
    if atc_from_event and isinstance(atc_from_event, str) and atc_from_event.strip():
        return atc_from_event.strip()[0].upper()  # first letter = ATC L1
    norm = norm_drug(drug)
    return CONMED_TO_ATC.get(norm, "OTH")


def categorize_yes_no(v):
    if v is None: return None
    s = str(v).strip().lower()
    if s in ("positive", "pos", "yes", "y", "1", "true"): return "pos"
    if s in ("negative", "neg", "no", "n", "0", "false"): return "neg"
    return "unknown"


def extract_baseline(d):
    bl = d.get("baseline_enriched", {})
    out = {}
    if bl.get("age") is not None: out["age"] = int(bl["age"])
    if bl.get("sex"):
        s = str(bl["sex"]).strip().lower()
        out["sex"] = "F" if s.startswith("f") else "M" if s.startswith("m") else "unknown"
    if bl.get("nodes_examined") is not None: out["nodes_examined"] = int(bl["nodes_examined"])
    if bl.get("nodes_positive") is not None: out["nodes_positive"] = int(bl["nodes_positive"])
    if bl.get("histology"): out["histology"] = bl["histology"]
    if bl.get("tumor_grade"): out["tumor_grade"] = bl["tumor_grade"]
    if bl.get("margin_status"): out["margin_status"] = bl["margin_status"]
    er = categorize_yes_no(bl.get("er_status"))
    if er: out["er"] = er
    pr = categorize_yes_no(bl.get("pr_status"))
    if pr: out["pr"] = pr
    out["her2"] = "neg"  # BCIRG 005 inclusion criterion
    return out


def extract_outcomes(d, max_day):
    o = d.get("outcomes", {}) or {}
    return {
        "death": bool(o.get("os_event") or o.get("death")),
        "death_day": int(o["os_day"]) if o.get("os_day") is not None else (int(o["death_day"]) if o.get("death_day") is not None else None),
        "death_cause": None,
        "dfs_event": bool(o.get("dfs_event")),
        "dfs_event_day": int(o["dfs_day"]) if o.get("dfs_day") is not None else None,
        "follow_up_days": int(o["last_followup_day"]) if o.get("last_followup_day") is not None else max_day,
        "off_treatment_reason": None,
    }


def convert_chemo_cycle_to_treatments(ev):
    rows = []
    det = ev.get("details", {}) or {}
    drugs_list = det.get("drugs")
    if drugs_list:
        for dr in drugs_list:
            name = norm_drug(dr.get("name"))
            if not name: continue
            dose_value = dr.get("planned_dose") if dr.get("planned_dose") is not None else dr.get("actual_dose")
            dose_unit = dr.get("planned_dose_unit") if dr.get("planned_dose") is not None else dr.get("actual_dose_unit")
            rows.append({
                "drug": name,
                "dose_value": float(dose_value) if dose_value is not None else None,
                "dose_unit": dose_unit if dose_unit else None,
                "route": norm_route(dr.get("route")),
                "is_protocol_treatment": True,
                "regimen_label": det.get("visit") or det.get("regimen"),
            })
    else:
        # Older BC3 format may have flat fields
        name = norm_drug(det.get("drug_name") or det.get("name"))
        if name:
            rows.append({
                "drug": name,
                "dose_value": None,
                "dose_unit": None,
                "route": norm_route(det.get("route")),
                "is_protocol_treatment": True,
                "regimen_label": det.get("visit"),
            })
    return rows


def convert_ae(ev):
    det = ev.get("details", {}) or {}
    term, soc = map_ae_term(det.get("term"))
    grade = det.get("grade")
    return {
        "term": term, "term_raw": det.get("term"), "soc": soc,
        "grade": int(grade) if grade is not None else None,
        "serious": bool(det.get("serious")),
        "action_taken": det.get("action_med") if det.get("action_med") and str(det["action_med"]).lower() != "none" else None,
        "start_day": int(ev["day"]) if ev.get("day") is not None else None,
        "end_day": None,
    }


def convert_conmed(ev):
    det = ev.get("details", {}) or {}
    name = norm_drug(det.get("drug_name"))
    atc = map_conmed(name, det.get("atc_code"))
    dose_val = det.get("dose")
    try:
        dose_val_f = float(dose_val) if dose_val not in (None, "") else None
    except (ValueError, TypeError):
        dose_val_f = None
    return {
        "drug": name,
        "atc_l1": atc,
        "dose_value": dose_val_f,
        "dose_unit": det.get("dose_unit") if det.get("dose_unit") else None,
        "route": norm_route(det.get("route")),
        "indication": det.get("indication") if det.get("indication") else det.get("context"),
    }


def infer_chemo_cycle_days(events):
    """
    BC3 fix: most chemo_cycle events have day=null. Infer from earliest co-cycle event.
    Cycle membership uses EVENT_ID (CYCLE1, CYCLE2...) on raw rows OR cycle_no in details.
    """
    # Build map: cycle_label -> earliest day from any event tagged with same cycle
    cycle_day = {}
    for e in events:
        if e.get("day") is None: continue
        # Various sources tag cycle: raw_pctx_row.EVENT_ID, raw_ae_row.EVENT_ID, raw_diag1_row.EVENT_ID
        for raw_key in ("raw_pctx_row", "raw_ae_row", "raw_diag1_row"):
            raw = e.get(raw_key, {}) or {}
            ev_id = raw.get("EVENT_ID")
            if isinstance(ev_id, str) and ev_id.startswith("CYCLE"):
                d = e["day"]
                cycle_day[ev_id] = min(cycle_day.get(ev_id, d), d)
    # Now patch chemo_cycle events lacking day
    patched = []
    for e in events:
        if e.get("type") == "chemo_cycle" and e.get("day") is None:
            label = (e.get("details") or {}).get("cycle_label")
            cn = (e.get("details") or {}).get("cycle_no")
            inferred = cycle_day.get(label) or cycle_day.get(f"CYCLE{cn}")
            if inferred is not None:
                e = dict(e); e["day"] = inferred
        patched.append(e)
    return patched


def group_into_visits(events):
    """BC3 visit grouping: same rule as BC2 (chemo_cycle = anchor) with day inference."""
    events = infer_chemo_cycle_days(events)
    def has_day(e): return e.get("day") is not None
    cycles = sorted([e for e in events if e.get("type") == "chemo_cycle" and has_day(e)], key=lambda x: x["day"])
    surgeries = sorted([e for e in events if e.get("type") == "surgery" and has_day(e)], key=lambda x: x["day"])
    aes = sorted([e for e in events if e.get("type") == "ae" and has_day(e)], key=lambda x: x["day"])
    cms = sorted([e for e in events if e.get("type") == "conmed" and has_day(e)], key=lambda x: x["day"])
    cycle_starts = [c["day"] for c in cycles]

    def assign_to_cycle(day):
        if day is None: return None
        for i, cs in enumerate(cycle_starts):
            next_cs = cycle_starts[i + 1] if i + 1 < len(cycle_starts) else cs + 21
            if cs - 1 <= day < next_cs:
                return i
        return None

    cycle_aes = defaultdict(list)
    cycle_cms = defaultdict(list)
    orphan_aes, orphan_cms = [], []
    for e in aes:
        idx = assign_to_cycle(e.get("day"))
        (cycle_aes[idx] if idx is not None else orphan_aes).append(e) if idx is not None else orphan_aes.append(e)
    # The line above is buggy; rewrite cleanly:
    cycle_aes.clear(); orphan_aes.clear()
    for e in aes:
        idx = assign_to_cycle(e.get("day"))
        if idx is not None: cycle_aes[idx].append(e)
        else: orphan_aes.append(e)
    for e in cms:
        idx = assign_to_cycle(e.get("day"))
        if idx is not None: cycle_cms[idx].append(e)
        else: orphan_cms.append(e)

    visits = []
    for s in surgeries:
        visits.append({
            "day_from_c1d1": int(s["day"]),
            "cycle_number": None, "visit_type": "baseline",
            "treatments": [], "labs": [], "aes": [], "conmeds": [], "vitals": {},
            "_baseline_surgery": (s.get("details") or {}).get("procedure"),
        })
    for i, c in enumerate(cycles):
        visits.append({
            "day_from_c1d1": int(c["day"]),
            "cycle_number": (c.get("details") or {}).get("cycle_no") or (i + 1),
            "visit_type": "treatment",
            "treatments": convert_chemo_cycle_to_treatments(c),
            "labs": [],
            "aes": [convert_ae(e) for e in cycle_aes.get(i, [])],
            "conmeds": [convert_conmed(e) for e in cycle_cms.get(i, [])],
            "vitals": {},
            "_regimen_visit": (c.get("details") or {}).get("visit"),
        })
    orphan_days = sorted(set([e.get("day") for e in orphan_aes + orphan_cms if e.get("day") is not None]))
    for day in orphan_days:
        visits.append({
            "day_from_c1d1": int(day),
            "cycle_number": None, "visit_type": "safety_followup",
            "treatments": [], "labs": [],
            "aes": [convert_ae(e) for e in orphan_aes if e.get("day") == day],
            "conmeds": [convert_conmed(e) for e in orphan_cms if e.get("day") == day],
            "vitals": {},
        })

    visits.sort(key=lambda v: v["day_from_c1d1"])
    prev_day = None
    for i, v in enumerate(visits):
        v["visit_idx"] = i
        v["delta_days_from_prev"] = (v["day_from_c1d1"] - prev_day) if prev_day is not None else 0
        prev_day = v["day_from_c1d1"]
    return visits


def convert_one_patient(d):
    pid = d["patient_id"]
    bl = d.get("baseline_enriched", {})
    rand_treat = bl.get("rand_treat", "AC->T")
    arm_label = "AC_T" if rand_treat == "AC->T" else str(rand_treat).replace(" ", "_").replace("/", "_")

    events = d.get("events_enriched", []) or []
    visits = group_into_visits(events)
    max_day = max([v["day_from_c1d1"] for v in visits], default=0)

    raw = {"BC3": {"rand_treat": rand_treat, "trial_name": d.get("trial_name")}}
    if bl.get("rand_day") is not None:
        raw["BC3"]["rand_day"] = bl["rand_day"]

    return {
        "patient_id": f"BC3_{pid}",
        "trial_label": "BC3",
        "trial_id": "NCT00312208",
        "arm_id": 0,
        "arm_label": arm_label,
        "baseline": extract_baseline(d),
        "visits": visits,
        "outcomes": extract_outcomes(d, max_day),
        "_raw": raw,
    }


def validate(p):
    errs = []
    if not p["visits"]:
        errs.append("V2: no visits")
    days = [v["day_from_c1d1"] for v in p["visits"]]
    if days != sorted(days):
        errs.append("V2: visits not sorted")
    valid_socs = set(AE_TO_SOC.values()) | {"OTH"}
    for v in p["visits"]:
        for ae in v["aes"]:
            if ae["soc"] not in valid_socs:
                errs.append(f"V4: bad SOC {ae['soc']}")
                break
    if p["outcomes"]["death"] and p["outcomes"]["death_day"] is None:
        errs.append("V7: death=True but death_day=null")
    return errs


def main():
    n_total = n_written = n_skipped = 0
    err_counter = Counter()
    arm_dist = Counter()
    visit_count, ae_count, cm_count = [], [], []

    with open(OUT_PATH, "w", encoding="utf-8") as fout:
        for f in sorted(os.listdir(SRC)):
            if not f.endswith(".json"): continue
            n_total += 1
            try:
                d = json.load(open(SRC / f, encoding="utf-8"))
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

    print(f"=== BC3 conversion summary ===")
    print(f"Total: {n_total}, Written: {n_written}, Skipped: {n_skipped}")
    print(f"Errors: {dict(err_counter)}")
    print(f"Arm distribution: {dict(arm_dist)}")
    if visit_count:
        print(f"Visits/patient: mean={st.mean(visit_count):.1f}, median={st.median(visit_count):.0f}, max={max(visit_count)}")
        print(f"AEs/patient:    mean={st.mean(ae_count):.1f}, median={st.median(ae_count):.0f}, max={max(ae_count)}")
        print(f"Conmeds/patient: mean={st.mean(cm_count):.1f}, median={st.median(cm_count):.0f}, max={max(cm_count)}")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
