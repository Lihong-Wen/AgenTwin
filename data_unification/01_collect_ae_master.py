"""
P1/W1/step-1: Collect all unique AE terms across 4 trials (BC2, BC3, COLO, PROSTATE)
into one CSV. Output is the input for the MedDRA SOC mapping step.

For each trial, we record: original term, normalized term (upper/strip), per-trial frequency.
Run with the project Python environment.
"""
import os, json
from collections import Counter
import pandas as pd

BASE = r"data/pds_raw"
OUT_DIR = r"data_unification/outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def collect_bc2():
    meta = json.load(open(f"{BASE}/BC2/dualstream_ready_gpt/bc2_meta.json"))
    terms = [k.split("::", 1)[1] for k in meta["vocab"]["subtype2id"] if k.startswith("ae::")]
    return Counter(terms)


def collect_bc3():
    cnt = Counter()
    bc3_dir = f"{BASE}/BC3/AllProvidedFiles_118/processed_output_bc3_full_events"
    for f in os.listdir(bc3_dir):
        d = json.load(open(os.path.join(bc3_dir, f)))
        for ev in d.get("events_enriched", []):
            if ev.get("type") == "ae":
                term = (ev.get("details") or {}).get("term")
                if term:
                    cnt[term] += 1
    return cnt


def collect_colo():
    v = json.load(open(f"{BASE}/COLO/ae_vocab.json"))
    keys = list(v.keys()) if isinstance(v, dict) else list(v)
    return Counter({k: 1 for k in keys})


def collect_prostate():
    v = json.load(open(f"{BASE}/PROSTATE/gpt analyse/tropic_ae_vocab_top50.json"))
    items = list(v.values()) if isinstance(v, dict) else list(v)
    return Counter({str(t): 1 for t in items})


def main():
    collectors = {"BC2": collect_bc2, "BC3": collect_bc3, "COLO": collect_colo, "PROSTATE": collect_prostate}
    rows = []
    per_trial_n = {}
    for trial, fn in collectors.items():
        c = fn()
        per_trial_n[trial] = len(c)
        for term, freq in c.items():
            rows.append({"trial": trial, "term_raw": term, "term_norm": term.upper().strip(), "frequency": freq})

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_DIR}/ae_master_raw.csv", index=False, encoding="utf-8-sig")

    # Pivot to wide: term_norm × trial
    wide = (
        df.groupby(["term_norm", "trial"])["frequency"].sum().unstack(fill_value=0).astype(int)
    )
    wide["n_trials"] = (wide > 0).sum(axis=1)
    wide = wide.sort_values("n_trials", ascending=False)
    wide.to_csv(f"{OUT_DIR}/ae_master_wide.csv", encoding="utf-8-sig")

    print("=== AE master collection summary ===")
    print(f"Per-trial unique terms: {per_trial_n}")
    print(f"Union (normalized) unique terms: {df['term_norm'].nunique()}")
    print()
    print("Distribution of term presence (in N out of 4 trials):")
    print(wide["n_trials"].value_counts().sort_index().to_string())
    print()
    print("Terms shared by all 4 trials:")
    shared4 = wide[wide["n_trials"] == 4].index.tolist()
    print(f"  count={len(shared4)}")
    print(f"  list={shared4}")
    print()
    print("Sample of trial-pair shared (n_trials==2 or 3), top 20:")
    print(wide[wide["n_trials"].isin([2, 3])].head(20).to_string())
    print()
    print(f"Output written to:\n  {OUT_DIR}/ae_master_raw.csv\n  {OUT_DIR}/ae_master_wide.csv")


if __name__ == "__main__":
    main()
