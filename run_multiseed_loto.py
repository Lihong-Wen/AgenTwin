"""
Multi-seed LOTO clean rerun for E3 confidence intervals.

3 seeds × 4 hold-outs × {off, structured} = 24 runs at 30 epoch each.

Same off baseline + structured trained in same conditions (CUDA non-determinism
controlled per seed) gives apples-to-apples deltas with mean ± std.
"""
import subprocess, json, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = "python"  # set to your interpreter if not on PATH
ALL_TRIALS = ["BC1", "BC2", "COLO", "PROSTATE"]
SEEDS = list(range(1, 11))  # extended 5 -> 10: PROSTATE std ≈ 0.22 at N=5, needs more seeds
EPOCHS = 30
BATCH = 64
PATIENCE = 8              # early-stop patience (epochs); 0 disables
SKIP_EXISTING = True      # skip a run if its metrics.csv already exists


def run_one(held_out, use_protocol, seed, encoder="structured"):
    train_trials = [t for t in ALL_TRIALS if t != held_out]
    proto_tag = "proto_off" if not use_protocol else f"proto_on_{encoder}"
    run_name = f"e3ms_seed{seed}_LOTO_{held_out}_{proto_tag}"
    metrics_path = ROOT / "runs" / run_name / "metrics.csv"
    if SKIP_EXISTING and metrics_path.exists():
        print(f">>> SKIP {run_name} (metrics.csv exists)", flush=True)
        eval_path = ROOT / "runs" / run_name / "held_out_eval.json"
        if eval_path.exists():
            return {"held_out": held_out, "seed": seed, "use_protocol": use_protocol,
                    "encoder": encoder if use_protocol else None,
                    "run_name": run_name, "status": "skipped", **json.load(open(eval_path))}
        return {"held_out": held_out, "seed": seed, "use_protocol": use_protocol,
                "run_name": run_name, "status": "skipped"}
    cmd = [
        PYTHON, "train_base.py",
        "--model", "transformer_cpm",
        "--epochs", str(EPOCHS),
        "--device", "cuda",
        "--batch_size", str(BATCH),
        "--patience", str(PATIENCE),
        "--seed", str(seed),
        "--trials", *train_trials,
        "--train_trials", *train_trials,
        "--eval_held_out", held_out,
        "--run_name", run_name,
    ]
    if use_protocol:
        cmd += ["--use_protocol", "--protocol_encoder_type", encoder]
    print(f">>> {run_name}", flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        return {"held_out": held_out, "seed": seed, "use_protocol": use_protocol,
                "error": res.stderr[-500:]}
    eval_path = ROOT / "runs" / run_name / "held_out_eval.json"
    if eval_path.exists():
        return {"held_out": held_out, "seed": seed, "use_protocol": use_protocol,
                "encoder": encoder if use_protocol else None,
                "run_name": run_name, **json.load(open(eval_path))}
    return {"held_out": held_out, "seed": seed, "use_protocol": use_protocol,
            "run_name": run_name, "error": "no eval json"}


def main():
    results = []
    for seed in SEEDS:
        for ho in ALL_TRIALS:
            for use_proto in [False, True]:
                r = run_one(ho, use_proto, seed)
                results.append(r)
                print(f"   -> {r.get('metrics',{}).get('loss','ERR')}", flush=True)
    out_path = ROOT / "runs" / "e3_multiseed_loto_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # Aggregate per (hold-out, use_proto) across seeds
    agg = {}
    for r in results:
        if not r.get("metrics"): continue
        key = (r["held_out"], r["use_protocol"])
        agg.setdefault(key, []).append(r["metrics"]["loss"])

    print("\n=== Multi-seed E3 LOTO summary (3 seeds) ===")
    print(f"{'Hold-out':<10} | {'off mean':>10} | {'off std':>9} | {'struct mean':>12} | {'struct std':>11} | {'mean delta':>11}")
    print("-" * 80)
    for ho in ALL_TRIALS:
        offs = agg.get((ho, False), [])
        sts = agg.get((ho, True), [])
        if offs and sts:
            om = statistics.mean(offs); osd = statistics.stdev(offs) if len(offs) > 1 else 0
            sm = statistics.mean(sts); ssd = statistics.stdev(sts) if len(sts) > 1 else 0
            d = sm - om
            print(f"{ho:<10} | {om:>10.4f} | {osd:>9.4f} | {sm:>12.4f} | {ssd:>11.4f} | {d:+11.4f}")
        else:
            print(f"{ho:<10} | -- | -- | -- | -- | --")


if __name__ == "__main__":
    main()
