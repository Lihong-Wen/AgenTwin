"""
Clean rerun of ClinicalBERT LOTO (fixes L6 — off baseline non-determinism).

Reuses existing e3ms_seed{1,2,3}_LOTO_{trial}_proto_off baselines and adds
matching e3ms_seed{1,2,3}_LOTO_{trial}_proto_on_clinical_bert runs at the
same 30 epoch / batch 64 / seed setup.

3 seeds x 4 hold-outs = 12 new runs. Estimated ~4 min each on GPU.
"""
import subprocess, json, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = "python"  # set to your interpreter if not on PATH
ALL_TRIALS = ["BC1", "BC2", "COLO", "PROSTATE"]
SEEDS = [1, 2, 3]
EPOCHS = 30
BATCH = 64
ENCODER = "clinical_bert"


def run_one(held_out, seed):
    train_trials = [t for t in ALL_TRIALS if t != held_out]
    run_name = f"e3ms_seed{seed}_LOTO_{held_out}_proto_on_{ENCODER}"
    cmd = [
        PYTHON, "train_base.py",
        "--model", "transformer_cpm",
        "--epochs", str(EPOCHS),
        "--device", "cuda",
        "--batch_size", str(BATCH),
        "--seed", str(seed),
        "--trials", *train_trials,
        "--train_trials", *train_trials,
        "--eval_held_out", held_out,
        "--run_name", run_name,
        "--use_protocol", "--protocol_encoder_type", ENCODER,
    ]
    print(f">>> {run_name}", flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        return {"held_out": held_out, "seed": seed, "use_protocol": True,
                "encoder": ENCODER, "run_name": run_name,
                "error": res.stderr[-500:]}
    eval_path = ROOT / "runs" / run_name / "held_out_eval.json"
    if eval_path.exists():
        return {"held_out": held_out, "seed": seed, "use_protocol": True,
                "encoder": ENCODER, "run_name": run_name,
                **json.load(open(eval_path))}
    return {"held_out": held_out, "seed": seed, "use_protocol": True,
            "encoder": ENCODER, "run_name": run_name, "error": "no eval json"}


def load_off_baseline(held_out, seed):
    """Load the existing structured-run off baseline (same seed)."""
    path = ROOT / "runs" / f"e3ms_seed{seed}_LOTO_{held_out}_proto_off" / "held_out_eval.json"
    if path.exists():
        return json.load(open(path))
    return None


def main():
    results = []
    # Run all 12 ClinicalBERT runs
    for seed in SEEDS:
        for ho in ALL_TRIALS:
            r = run_one(ho, seed)
            results.append(r)
            print(f"   -> loss = {r.get('metrics', {}).get('loss', 'ERR')}", flush=True)

    out_path = ROOT / "runs" / "e3_multiseed_clinical_bert_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # Aggregate per hold-out across seeds
    cb_by_ho = {}
    off_by_ho = {}
    for ho in ALL_TRIALS:
        cb_losses = []
        off_losses = []
        for seed in SEEDS:
            cb_run = next((r for r in results if r["held_out"] == ho and r["seed"] == seed), None)
            if cb_run and cb_run.get("metrics"):
                cb_losses.append(cb_run["metrics"]["loss"])
            off_eval = load_off_baseline(ho, seed)
            if off_eval and off_eval.get("metrics"):
                off_losses.append(off_eval["metrics"]["loss"])
        cb_by_ho[ho] = cb_losses
        off_by_ho[ho] = off_losses

    print("\n=== ClinicalBERT clean rerun (3 seeds, matched off baseline) ===")
    print(f"{'Hold-out':<10} | {'off mean':>10} | {'off std':>9} | {'CBert mean':>11} | {'CBert std':>10} | {'mean delta':>11}")
    print("-" * 80)
    for ho in ALL_TRIALS:
        offs = off_by_ho[ho]
        cbs = cb_by_ho[ho]
        if offs and cbs:
            om = statistics.mean(offs); osd = statistics.stdev(offs) if len(offs) > 1 else 0
            cm = statistics.mean(cbs); csd = statistics.stdev(cbs) if len(cbs) > 1 else 0
            d = cm - om
            print(f"{ho:<10} | {om:>10.4f} | {osd:>9.4f} | {cm:>11.4f} | {csd:>10.4f} | {d:+11.4f}")
        else:
            print(f"{ho:<10} | n_off={len(offs)} n_cb={len(cbs)} (incomplete)")


if __name__ == "__main__":
    main()
