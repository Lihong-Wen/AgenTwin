"""
P0#2: TWIN/EHRPD repro sanity check on BC1-only.

The original TWIN [Das'23] and EHRPD [Zhong'24] papers trained on a single
trial. We previously trained our reproductions on the 4-trial mixed corpus
(for shared-vocabulary head-to-head comparison). For a sanity check that our
reproductions are faithful to the original architectures, we additionally
train them on BC1 only and verify:
  (a) loss converges normally (not pathological)
  (b) BC1-val loss is in a reasonable range vs the 4-trial-trained variant
  (c) per-modality losses are within published ranges (where comparable)

Note: we use our shared 24 SOC + 15 ATC L1 + 9 drug-class vocabulary, not the
original 100-drug per-trial vocabulary, so absolute numbers are not directly
comparable to TWIN's published r=0.99 LPL/MPL. The point of this experiment
is to confirm our reproductions are not broken under single-trial training.

3 seeds x 2 methods (twin_repro, ehrpd_repro) x 1 corpus (BC1 only) = 6 GPU runs.
"""
import subprocess, json, statistics, csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = "python"  # set to your interpreter if not on PATH
SEEDS = [1, 2, 3]
EPOCHS = 50
BATCH = 64
METHODS = ["twin_repro", "ehrpd_repro"]


def run_one(method, seed):
    run_name = f"sanity_{method}_BC1only_seed{seed}"
    cmd = [
        PYTHON, "train_base.py",
        "--model", method,
        "--epochs", str(EPOCHS), "--device", "cuda", "--batch_size", str(BATCH),
        "--seed", str(seed),
        "--trials", "BC1",
        "--train_trials", "BC1",
        "--run_name", run_name,
    ]
    print(f">>> {run_name}", flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        return {"method": method, "seed": seed, "run_name": run_name, "error": res.stderr[-500:]}
    p = ROOT / "runs" / run_name / "metrics.csv"
    best = float("inf")
    best_row = None
    if p.exists():
        for r in csv.DictReader(open(p)):
            if r["split"] == "val":
                v = float(r["loss"])
                if v < best:
                    best = v; best_row = r
    return {
        "method": method, "seed": seed, "run_name": run_name,
        "best_val": best,
        "best_row": best_row,
    }


def main():
    results = []
    for method in METHODS:
        for seed in SEEDS:
            r = run_one(method, seed)
            results.append(r)
            print(f"   -> best_val: {r.get('best_val', 'ERR')}", flush=True)

    out_dir = ROOT / "runs" / "repro_sanity_bc1only"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "results.json", "w") as f: json.dump(results, f, indent=2, default=str)

    print("\n=== Repro sanity (BC1-only training, 3 seeds) ===")
    print(f"{'method':<14s} | {'mean BC1 val':>12s} | {'std':>6s} | {'per-seed':>30s}")
    summary = {}
    for method in METHODS:
        vals = [r["best_val"] for r in results if r["method"]==method and "best_val" in r]
        if vals:
            mean = statistics.mean(vals); std = statistics.stdev(vals) if len(vals)>1 else 0
            print(f"{method:<14s} | {mean:>12.4f} | {std:>6.4f} | {[round(v,4) for v in vals]}")
            summary[method] = {"mean":mean,"std":std,"vals":vals}

    # Compare to 4-trial-trained variant from existing runs
    print("\n=== Compared to 4-trial-trained baselines ===")
    base_4trial = {
        "twin_repro": "runs/twin_repro_50ep/metrics.csv",
        "ehrpd_repro": "runs/ehrpd_repro_50ep/metrics.csv",
    }
    for method, csvp in base_4trial.items():
        p = ROOT / csvp
        if not p.exists():
            print(f"  {method}: 4-trial baseline missing")
            continue
        best4 = float("inf")
        for r in csv.DictReader(open(p)):
            if r["split"] == "val":
                v = float(r["loss"])
                if v < best4: best4 = v
        if method in summary:
            mean1 = summary[method]["mean"]
            print(f"  {method:<14s}  4-trial val={best4:.4f}  vs  BC1-only mean val={mean1:.4f}  Δ={mean1-best4:+.4f}")
            summary[method]["four_trial_val"] = best4

    with open(out_dir / "summary.json", "w") as f: json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
