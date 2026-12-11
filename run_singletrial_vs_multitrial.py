"""
P0#5: Single-trial vs multi-trial training ablation.

Justifies the 4-trial corpus contribution (B): does training on 4 trials
actually beat training on BC1 alone, when both are evaluated on BC1?

3 seeds × {single-BC1, multi-4-trial} = 6 runs at 30 epochs each on GPU.
"""
import subprocess, json, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = "python"  # set to your interpreter if not on PATH
SEEDS = [1, 2, 3]
EPOCHS = 30
BATCH = 64


def run_one(seed: int, mode: str):
    if mode == "single":
        train_trials = ["BC1"]
        run_name = f"abl_singletrial_BC1_seed{seed}"
    else:
        train_trials = ["BC1", "BC2", "COLO", "PROSTATE"]
        run_name = f"abl_multitrial_BC1eval_seed{seed}"
    cmd = [
        PYTHON, "train_base.py",
        "--model", "transformer_cpm",
        "--epochs", str(EPOCHS),
        "--device", "cuda",
        "--batch_size", str(BATCH),
        "--seed", str(seed),
        "--trials", "BC1",
        "--train_trials", *train_trials,
        "--run_name", run_name,
    ]
    print(f">>> {run_name}", flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        return {"seed": seed, "mode": mode, "run_name": run_name,
                "error": res.stderr[-500:]}
    # Best val from metrics.csv
    import csv
    p = ROOT / "runs" / run_name / "metrics.csv"
    if not p.exists():
        return {"seed": seed, "mode": mode, "run_name": run_name, "error": "no metrics.csv"}
    best = float("inf")
    for r in csv.DictReader(open(p)):
        if r["split"] == "val":
            v = float(r["loss"])
            if v < best: best = v
    return {"seed": seed, "mode": mode, "run_name": run_name, "best_val_bc1": best}


def main():
    results = []
    for seed in SEEDS:
        for mode in ["single", "multi"]:
            r = run_one(seed, mode)
            results.append(r)
            print(f"   -> best BC1 val: {r.get('best_val_bc1', 'ERR')}", flush=True)

    out = ROOT / "runs" / "abl_singletrial_vs_multitrial.json"
    with open(out, "w") as f: json.dump(results, f, indent=2)

    # Summary
    sing = [r["best_val_bc1"] for r in results if r["mode"]=="single" and "best_val_bc1" in r]
    mult = [r["best_val_bc1"] for r in results if r["mode"]=="multi"  and "best_val_bc1" in r]
    print("\n=== Single-trial vs Multi-trial (BC1 val) ===")
    if sing:
        print(f"Single-BC1 ({len(sing)} seeds):  mean={statistics.mean(sing):.4f}  std={statistics.stdev(sing) if len(sing)>1 else 0:.4f}  vals={[round(v,4) for v in sing]}")
    if mult:
        print(f"Multi-4trial({len(mult)} seeds):  mean={statistics.mean(mult):.4f}  std={statistics.stdev(mult) if len(mult)>1 else 0:.4f}  vals={[round(v,4) for v in mult]}")
    if sing and mult:
        d = statistics.mean(mult) - statistics.mean(sing)
        print(f"Delta multi-single = {d:+.4f}  ({d/statistics.mean(sing)*100:+.1f}%)")
        print(f"  (negative = multi-trial helps; positive = single-trial alone is better)")


if __name__ == "__main__":
    main()
