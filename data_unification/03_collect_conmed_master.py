"""
P1/W1/step-1.3a: Collect all conmed/medication entries across 4 trials.
BC2 (raw druging.sas7bdat) and BC3 (events_enriched) already carry ATC codes -
we extract them. COLO and PROSTATE only have drug name vocabularies -
need ATC mapping in the next step.
"""
import os, json
from collections import Counter, defaultdict
import pandas as pd

BASE = r"data/pds_raw"
OUT_DIR = r"data_unification/outputs"


def collect_bc2():
    """Drug name + ATC level-1 from raw druging.sas7bdat."""
    fp = f"{BASE}/BC2/AllProvidedFiles_127/sanofi_XRP6976_RP56976_PR-315/druging.sas7bdat"
    df = pd.read_sas(fp, encoding="latin1")
    rows = []
    for _, r in df.iterrows():
        name = (r.get("DRUGNAM") or "").strip().upper()
        atc = (r.get("ATCCODE") or "").strip()
        if name:
            rows.append({"trial": "BC2", "drug": name, "atc_lvl1": atc[:1] if atc else None})
    return rows


def collect_bc3():
    """Drug name + ATC level-1 from events_enriched."""
    bc3_dir = f"{BASE}/BC3/AllProvidedFiles_118/processed_output_bc3_full_events"
    rows = []
    for f in os.listdir(bc3_dir):
        d = json.load(open(os.path.join(bc3_dir, f)))
        for ev in d.get("events_enriched", []):
            if ev.get("type") == "conmed":
                det = ev.get("details") or {}
                name = (det.get("drug_name") or "").strip().upper()
                atc = (det.get("atc_code") or "").strip()
                if name:
                    rows.append({"trial": "BC3", "drug": name, "atc_lvl1": atc[:1] if atc else None})
    return rows


def collect_colo():
    v = json.load(open(f"{BASE}/COLO/conmed_vocab.json"))
    keys = list(v.keys()) if isinstance(v, dict) else list(v)
    return [{"trial": "COLO", "drug": k.strip().upper(), "atc_lvl1": None} for k in keys]


def collect_prostate():
    v = json.load(open(f"{BASE}/PROSTATE/gpt analyse/tropic_conmed_vocab_top120.json"))
    items = list(v.values()) if isinstance(v, dict) else list(v)
    return [{"trial": "PROSTATE", "drug": str(t).strip().upper(), "atc_lvl1": None} for t in items]


def main():
    rows = collect_bc2() + collect_bc3() + collect_colo() + collect_prostate()
    df_long = pd.DataFrame(rows)

    # frequency per (trial, drug)
    freq = df_long.groupby(["trial", "drug"]).size().reset_index(name="frequency")
    # Use whichever ATC is non-null per (trial, drug)
    atc = df_long.dropna(subset=["atc_lvl1"]).groupby(["trial", "drug"])["atc_lvl1"].first().reset_index()
    df = freq.merge(atc, on=["trial", "drug"], how="left")
    df.to_csv(f"{OUT_DIR}/conmed_master_long.csv", index=False, encoding="utf-8-sig")

    # Wide view: drug × trial frequency
    wide = (df.pivot_table(index="drug", columns="trial", values="frequency", fill_value=0)
              .astype(int))
    for c in ["BC2", "BC3", "COLO", "PROSTATE"]:
        if c not in wide.columns: wide[c] = 0
    wide["total_freq"] = wide[["BC2", "BC3", "COLO", "PROSTATE"]].sum(axis=1)
    wide["n_trials"] = (wide[["BC2", "BC3", "COLO", "PROSTATE"]] > 0).sum(axis=1)

    # Pull known ATC from BC2/BC3 onto each drug row (drug name as key)
    known_atc = (df.dropna(subset=["atc_lvl1"]).groupby("drug")["atc_lvl1"].first())
    wide["atc_known"] = wide.index.map(known_atc)
    wide = wide.sort_values(["n_trials", "total_freq"], ascending=[False, False])
    wide.to_csv(f"{OUT_DIR}/conmed_master_wide.csv", encoding="utf-8-sig")

    print("=== Conmed master collection ===")
    print(f"Per-trial unique drugs: {df.groupby('trial')['drug'].nunique().to_dict()}")
    print(f"Union (normalized) unique drugs: {wide.shape[0]}")
    print()
    print("Distribution of drug presence (in N out of 4 trials):")
    print(wide["n_trials"].value_counts().sort_index().to_string())
    print()
    print("ATC coverage in master list:")
    print(f"  drugs with known ATC (from BC2/BC3): {wide['atc_known'].notna().sum()}")
    print(f"  drugs WITHOUT known ATC (need mapping): {wide['atc_known'].isna().sum()}")
    print()
    print("Top 30 drugs by total_freq across trials:")
    print(wide.head(30)[["BC2", "BC3", "COLO", "PROSTATE", "n_trials", "total_freq", "atc_known"]].to_string())
    print()
    print(f"Output: {OUT_DIR}/conmed_master_long.csv, conmed_master_wide.csv")


if __name__ == "__main__":
    main()
