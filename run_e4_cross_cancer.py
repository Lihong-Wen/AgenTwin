"""
E4 Cross-cancer zero-shot protocol reasoning.

Train on BC1 + BC2 (both breast adjuvant) and evaluate zero-shot on:
  - COLO (mCRC, 2L)
  - PROSTATE (mCRPC, post-docetaxel)

Compare with vs without protocol encoder (structured) to test whether protocol
text alone enables generalization to a held-out cancer type.

4 runs total (2 held-out × 2 protocol settings) ~ 30 epochs each = ~30 min on GPU.
"""
import subprocess, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = "python"  # set to your interpreter if not on PATH
TRAIN_TRIALS = ["BC1", "BC2"]
HELDOUT_TRIALS = ["COLO", "PROSTATE"]
EPOCHS = 30
BATCH = 64
SEED = 1


def run_one(held_out: str, use_protocol: bool, encoder_type: str = "structured") -> dict:
    proto_tag = "proto_off" if not use_protocol else f"proto_on_{encoder_type}"
    run_name = f"e4_breastonly_to_{held_out}_{proto_tag}"
    cmd = [
        PYTHON, "train_base.py",
        "--model", "transformer_cpm",
        "--epochs", str(EPOCHS),
        "--device", "cuda",
        "--batch_size", str(BATCH),
        "--seed", str(SEED),
        "--trials", *TRAIN_TRIALS,
        "--train_trials", *TRAIN_TRIALS,
        "--eval_held_out", held_out,
        "--run_name", run_name,
    ]
    if use_protocol:
        cmd += ["--use_protocol", "--protocol_encoder_type", encoder_type]
    print(f"\n>>> RUN {run_name}")
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        print(f"FAILED: {res.stderr[-500:]}")
        return {"held_out": held_out, "use_protocol": use_protocol, "error": res.stderr[-500:]}
    eval_path = ROOT / "runs" / run_name / "held_out_eval.json"
    if eval_path.exists():
        return {"held_out": held_out, "use_protocol": use_protocol, "run_name": run_name,
                **json.load(open(eval_path))}
    return {"held_out": held_out, "use_protocol": use_protocol, "run_name": run_name, "error": "no eval json"}


def main():
    results = []
    for held in HELDOUT_TRIALS:
        for use_proto in [False, True]:
            r = run_one(held, use_proto)
            results.append(r)
            print(f"   -> {r.get('metrics', {}).get('loss', 'ERR')}")
    out_path = ROOT / "runs" / "e4_cross_cancer_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_path}")

    # ASCII table summary
    by_ho = {}
    for r in results:
        ho = r["held_out"]
        by_ho.setdefault(ho, {})
        if r.get("metrics"):
            by_ho[ho]["with" if r["use_protocol"] else "without"] = r["metrics"]["loss"]
    print("\n=== E4 Cross-cancer zero-shot summary ===")
    print(f"Train: {TRAIN_TRIALS}  ->  Test: {HELDOUT_TRIALS}")
    print(f"{'Held-out':<10} | {'no proto':>10} | {'+ struct proto':>15} | {'delta':>10}")
    print("-" * 56)
    for ho in HELDOUT_TRIALS:
        d = by_ho.get(ho, {})
        wo = d.get("without"); w = d.get("with")
        if wo is not None and w is not None:
            print(f"{ho:<10} | {wo:>10.4f} | {w:>15.4f} | {w-wo:+10.4f}")
        else:
            print(f"{ho:<10} | {str(wo):>10} | {str(w):>15} | --")
    print("\nNegative delta = protocol HELPS zero-shot transfer to new cancer type.")


if __name__ == "__main__":
    main()
