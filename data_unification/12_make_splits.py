"""
P1/W3/(a): Generate patient train/val/test splits for all 4 trials × 5 seeds.

Conventions:
- BC2: seed=42 respects existing dualstream split (801/106/87).
       seeds 1..5 are freshly generated stratified 80/10/10.
- BC3/COLO/PROSTATE: seeds 1..5 are freshly generated stratified 80/10/10.
- Stratification:
  - BC2: by arm_label (5 strata)
  - BC3: by dfs_event (binary)
  - COLO: random (single arm, outcomes pending raw SAS pull)
  - PROSTATE: random (same)

Output: data/splits/{trial}_seed{N}.json
  Each file: {"train": [pid, ...], "val": [...], "test": [...]}
"""
import json, random
from pathlib import Path
from collections import defaultdict, Counter

DATA = Path(r"data")
SPLIT_DIR = DATA / "splits"
SPLIT_DIR.mkdir(parents=True, exist_ok=True)

DUAL_DIR = Path(r"data/pds_raw/BC2/dualstream_ready_gpt")

SEEDS = [1, 2, 3, 4, 5]
DEFAULT_SEED = 42  # BC2 respects existing dualstream
RATIO = (0.8, 0.1, 0.1)


def load_unified(trial):
    fp = DATA / f"{trial}_unified.jsonl"
    return [json.loads(l) for l in open(fp, encoding="utf-8")]


def stratified_split(patients, key_fn, seed):
    """80/10/10 stratified by key_fn(patient)."""
    rng = random.Random(seed)
    by_key = defaultdict(list)
    for p in patients:
        by_key[key_fn(p)].append(p["patient_id"])
    train, val, test = [], [], []
    for key, pids in by_key.items():
        pids = sorted(pids)
        rng.shuffle(pids)
        n = len(pids)
        n_train = int(n * RATIO[0])
        n_val = int(n * RATIO[1])
        train.extend(pids[:n_train])
        val.extend(pids[n_train:n_train + n_val])
        test.extend(pids[n_train + n_val:])
    return sorted(train), sorted(val), sorted(test)


def respect_bc2_dualstream():
    """Map dualstream split file -> bc2 seed=42 split."""
    train, val, test = [], [], []
    for split_name, lst in [("train", train), ("val", val), ("test", test)]:
        with open(DUAL_DIR / f"bc2_patients_{split_name}.jsonl") as f:
            for line in f:
                p = json.loads(line)
                lst.append(f"BC2_{p['patient_id']}")
    return sorted(train), sorted(val), sorted(test)


def write_split(trial, seed, train, val, test):
    out = {"trial": trial, "seed": seed,
           "train": train, "val": val, "test": test,
           "n_train": len(train), "n_val": len(val), "n_test": len(test)}
    fp = SPLIT_DIR / f"{trial}_seed{seed}.json"
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    return fp


def main():
    summary = {}

    # --- BC2 ---
    bc2 = load_unified("BC2")
    print(f"BC2 patients: {len(bc2)}")
    # seed=42 respects dualstream
    tr, va, te = respect_bc2_dualstream()
    bc2_pids = {p["patient_id"] for p in bc2}
    # Filter out any pids no longer in unified (e.g. dropped V7)
    tr = [p for p in tr if p in bc2_pids]
    va = [p for p in va if p in bc2_pids]
    te = [p for p in te if p in bc2_pids]
    write_split("BC2", DEFAULT_SEED, tr, va, te)
    summary[f"BC2_seed{DEFAULT_SEED}"] = (len(tr), len(va), len(te))
    # seeds 1..5 stratified by arm_label
    arm_of = {p["patient_id"]: p["arm_label"] for p in bc2}
    for seed in SEEDS:
        tr, va, te = stratified_split(bc2, lambda p: p["arm_label"], seed)
        write_split("BC2", seed, tr, va, te)
        summary[f"BC2_seed{seed}"] = (len(tr), len(va), len(te))

    # --- BC3 stratified by dfs_event ---
    bc3 = load_unified("BC3")
    print(f"BC3 patients: {len(bc3)}")
    for seed in SEEDS:
        tr, va, te = stratified_split(bc3, lambda p: bool(p["outcomes"].get("dfs_event")), seed)
        write_split("BC3", seed, tr, va, te)
        summary[f"BC3_seed{seed}"] = (len(tr), len(va), len(te))

    # --- COLO random ---
    colo = load_unified("COLO")
    print(f"COLO patients: {len(colo)}")
    for seed in SEEDS:
        tr, va, te = stratified_split(colo, lambda p: 0, seed)
        write_split("COLO", seed, tr, va, te)
        summary[f"COLO_seed{seed}"] = (len(tr), len(va), len(te))

    # --- PROSTATE random ---
    pros = load_unified("PROSTATE")
    print(f"PROSTATE patients: {len(pros)}")
    for seed in SEEDS:
        tr, va, te = stratified_split(pros, lambda p: 0, seed)
        write_split("PROSTATE", seed, tr, va, te)
        summary[f"PROSTATE_seed{seed}"] = (len(tr), len(va), len(te))

    print()
    print("=== Splits summary ===")
    print(f"{'Split':<22} {'train':>6} {'val':>6} {'test':>6}")
    for name, (a, b, c) in summary.items():
        print(f"{name:<22} {a:>6} {b:>6} {c:>6}")
    print()
    print(f"All splits written to: {SPLIT_DIR}")


if __name__ == "__main__":
    main()
