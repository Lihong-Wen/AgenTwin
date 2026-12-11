"""
P1#1: E4 cross-cancer zero-shot, 3-seed.

Train on the two breast trials only (BC1+BC2), evaluate zero-shot on COLO and
PROSTATE, with vs without structured protocol conditioning.

3 seeds x 2 hold-outs x 2 settings = 12 GPU runs at 30 epochs each.
"""
import subprocess, json, statistics, csv, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = "python"  # set to your interpreter if not on PATH
SEEDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]   # extended 5 -> 10 (M5: firm up E4 significance)
EPOCHS = 30
BATCH = 64
PATIENCE = 8              # early-stop patience (epochs); 0 disables
SKIP_EXISTING = True
HOLDOUTS = ["COLO", "PROSTATE"]
TRAIN_TRIALS = ["BC1", "BC2"]


def run_one(holdout, seed, use_protocol):
    proto_tag = "proto_on_structured" if use_protocol else "proto_off"
    run_name = f"e4ms_seed{seed}_breastonly_{holdout}_{proto_tag}"
    metrics_path = ROOT / "runs" / run_name / "metrics.csv"
    if SKIP_EXISTING and metrics_path.exists():
        print(f">>> SKIP {run_name} (metrics.csv exists)", flush=True)
        eval_p = ROOT / "runs" / run_name / "held_out_eval.json"
        if eval_p.exists():
            return {"holdout": holdout, "seed": seed, "use_protocol": use_protocol,
                    "run_name": run_name, "status": "skipped", **json.load(open(eval_p))}
        return {"holdout": holdout, "seed": seed, "use_protocol": use_protocol,
                "run_name": run_name, "status": "skipped"}
    cmd = [
        PYTHON, "train_base.py",
        "--model", "transformer_cpm",
        "--epochs", str(EPOCHS), "--device", "cuda", "--batch_size", str(BATCH),
        "--patience", str(PATIENCE),
        "--seed", str(seed),
        "--trials", *TRAIN_TRIALS,
        "--train_trials", *TRAIN_TRIALS,
        "--eval_held_out", holdout,
        "--run_name", run_name,
    ]
    if use_protocol:
        cmd += ["--use_protocol", "--protocol_encoder_type", "structured"]
    print(f">>> {run_name}", flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        return {"holdout": holdout, "seed": seed, "use_protocol": use_protocol,
                "run_name": run_name, "error": res.stderr[-500:]}
    eval_p = ROOT / "runs" / run_name / "held_out_eval.json"
    if eval_p.exists():
        return {"holdout": holdout, "seed": seed, "use_protocol": use_protocol,
                "run_name": run_name, **json.load(open(eval_p))}
    return {"holdout": holdout, "seed": seed, "use_protocol": use_protocol,
            "run_name": run_name, "error": "no held_out_eval.json"}


def paired_bootstrap_diff(a, b, n_iter=5000, alpha=0.05):
    if len(a) != len(b) or len(a) < 2: return (None, None, None)
    rng = random.Random(0)
    diffs = [ai - bi for ai, bi in zip(a, b)]
    boots = []
    for _ in range(n_iter):
        idx = [rng.randrange(len(diffs)) for _ in diffs]
        boots.append(sum(diffs[i] for i in idx) / len(idx))
    boots.sort()
    return (sum(diffs)/len(diffs), boots[int(n_iter*alpha/2)], boots[int(n_iter*(1-alpha/2))])


def main():
    results = []
    for seed in SEEDS:
        for ho in HOLDOUTS:
            for use_proto in [False, True]:
                r = run_one(ho, seed, use_proto)
                results.append(r)
                print(f"   -> loss = {r.get('metrics',{}).get('loss','ERR')}", flush=True)

    out_dir = ROOT / "runs" / "e4_multiseed"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "results.json", "w") as f: json.dump(results, f, indent=2)

    print("\n=== E4 multi-seed (3 seeds, paired CI) ===")
    print(f"{'Hold-out':<10} | {'off mean':>10} {'std':>6} | {'struct mean':>12} {'std':>6} | {'paired Δ':>10} {'CI_lo':>8} {'CI_hi':>8}")
    summary = {}
    for ho in HOLDOUTS:
        offs = [r["metrics"]["loss"] for r in results
                if r["holdout"]==ho and not r["use_protocol"] and r.get("metrics")]
        sts  = [r["metrics"]["loss"] for r in results
                if r["holdout"]==ho and r["use_protocol"] and r.get("metrics")]
        if len(offs) == len(sts) == len(SEEDS):
            om = statistics.mean(offs); osd = statistics.stdev(offs)
            sm = statistics.mean(sts);  ssd = statistics.stdev(sts)
            d, lo, hi = paired_bootstrap_diff(sts, offs)
            print(f"{ho:<10} | {om:>10.4f} {osd:>6.4f} | {sm:>12.4f} {ssd:>6.4f} | {d:>+10.4f} {lo:>+8.4f} {hi:>+8.4f}")
            summary[ho] = {"off_mean":om,"off_std":osd,"struct_mean":sm,"struct_std":ssd,
                            "paired_delta":d,"ci_lo":lo,"ci_hi":hi}
    with open(out_dir / "summary.json", "w") as f: json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
