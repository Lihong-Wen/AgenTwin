"""
P1/W2/(b.6): Unified dataloader sanity check + cross-trial stats.
Loads all 4 *_unified.jsonl, validates schema, dumps stats to UNIFIED_STATS.json.
"""
import json, statistics as st
from pathlib import Path
from collections import Counter, defaultdict

DATA_DIR = Path(r"data")
OUT_PATH = DATA_DIR / "UNIFIED_STATS.json"

TRIALS = ["BC2", "BC3", "COLO", "PROSTATE"]


def load_trial(label):
    """Yield patients one at a time."""
    fp = DATA_DIR / f"{label}_unified.jsonl"
    with open(fp, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def compute_stats(label):
    n_patients = 0
    n_visits = 0
    n_aes = 0
    n_conmeds = 0
    arm_dist = Counter()
    soc_dist = Counter()
    atc_dist = Counter()
    visit_types = Counter()
    visits_per_pt = []
    aes_per_pt = []
    conmeds_per_pt = []
    deaths = 0
    progression = 0
    dfs_event = 0

    for p in load_trial(label):
        n_patients += 1
        arm_dist[p["arm_label"]] += 1
        v = p["visits"]
        visits_per_pt.append(len(v))
        n_visits += len(v)
        ae_n = sum(len(x["aes"]) for x in v)
        cm_n = sum(len(x["conmeds"]) for x in v)
        aes_per_pt.append(ae_n)
        conmeds_per_pt.append(cm_n)
        n_aes += ae_n
        n_conmeds += cm_n
        for visit in v:
            visit_types[visit["visit_type"]] += 1
            for ae in visit["aes"]:
                soc_dist[ae["soc"]] += 1
            for cm in visit["conmeds"]:
                atc_dist[cm["atc_l1"]] += 1
        if p["outcomes"].get("death"): deaths += 1
        if p["outcomes"].get("progression"): progression += 1
        if p["outcomes"].get("dfs_event"): dfs_event += 1

    return {
        "trial": label,
        "n_patients": n_patients,
        "arm_distribution": dict(arm_dist),
        "n_visits_total": n_visits,
        "n_aes_total": n_aes,
        "n_conmeds_total": n_conmeds,
        "visits_per_patient": {
            "mean": round(st.mean(visits_per_pt), 1) if visits_per_pt else 0,
            "median": int(st.median(visits_per_pt)) if visits_per_pt else 0,
            "min": min(visits_per_pt) if visits_per_pt else 0,
            "max": max(visits_per_pt) if visits_per_pt else 0,
        },
        "aes_per_patient": {
            "mean": round(st.mean(aes_per_pt), 1) if aes_per_pt else 0,
            "median": int(st.median(aes_per_pt)) if aes_per_pt else 0,
            "max": max(aes_per_pt) if aes_per_pt else 0,
        },
        "conmeds_per_patient": {
            "mean": round(st.mean(conmeds_per_pt), 1) if conmeds_per_pt else 0,
            "median": int(st.median(conmeds_per_pt)) if conmeds_per_pt else 0,
            "max": max(conmeds_per_pt) if conmeds_per_pt else 0,
        },
        "visit_type_distribution": dict(visit_types),
        "soc_distribution": dict(soc_dist),
        "atc_distribution": dict(atc_dist),
        "outcomes": {
            "deaths": deaths,
            "progression": progression,
            "dfs_event": dfs_event,
        },
    }


def main():
    all_stats = {}
    grand_total = {"patients": 0, "visits": 0, "aes": 0, "conmeds": 0}
    grand_soc = Counter(); grand_atc = Counter()

    for label in TRIALS:
        s = compute_stats(label)
        all_stats[label] = s
        grand_total["patients"] += s["n_patients"]
        grand_total["visits"] += s["n_visits_total"]
        grand_total["aes"] += s["n_aes_total"]
        grand_total["conmeds"] += s["n_conmeds_total"]
        for soc, c in s["soc_distribution"].items(): grand_soc[soc] += c
        for atc, c in s["atc_distribution"].items(): grand_atc[atc] += c

    all_stats["GRAND_TOTAL"] = grand_total
    all_stats["GRAND_SOC_DISTRIBUTION"] = dict(grand_soc.most_common())
    all_stats["GRAND_ATC_DISTRIBUTION"] = dict(grand_atc.most_common())

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2, ensure_ascii=False)

    # Pretty print summary
    print("=" * 70)
    print("UNIFIED 4-TRIAL DATASET STATS")
    print("=" * 70)
    print(f"{'Trial':<10} {'n':>5} {'visits':>8} {'AEs':>8} {'conmeds':>8} {'arm':<25}")
    print("-" * 70)
    for label in TRIALS:
        s = all_stats[label]
        arm = list(s["arm_distribution"].keys())[0] if len(s["arm_distribution"]) == 1 else f"{len(s['arm_distribution'])} arms"
        print(f"{label:<10} {s['n_patients']:>5} {s['n_visits_total']:>8} {s['n_aes_total']:>8} {s['n_conmeds_total']:>8} {arm:<25}")
    print("-" * 70)
    gt = all_stats["GRAND_TOTAL"]
    print(f"{'TOTAL':<10} {gt['patients']:>5} {gt['visits']:>8} {gt['aes']:>8} {gt['conmeds']:>8}")
    print()
    print("Per-trial detail:")
    for label in TRIALS:
        s = all_stats[label]
        print(f"\n  {label}:")
        print(f"    arms: {s['arm_distribution']}")
        print(f"    visits/patient: {s['visits_per_patient']}")
        print(f"    AEs/patient:    {s['aes_per_patient']}")
        print(f"    conmeds/patient: {s['conmeds_per_patient']}")
        print(f"    visit types:    {s['visit_type_distribution']}")
        print(f"    outcomes:       {s['outcomes']}")
    print()
    print("Cross-trial SOC distribution (top 10):")
    for soc, n in list(grand_soc.most_common())[:10]:
        print(f"  {soc}: {n}")
    print()
    print("Cross-trial ATC L1 distribution (top 10):")
    for atc, n in list(grand_atc.most_common())[:10]:
        print(f"  {atc}: {n}")
    print()
    print(f"Stats written to: {OUT_PATH}")


if __name__ == "__main__":
    main()
