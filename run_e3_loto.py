"""
E3 Leave-One-Trial-Out (LOTO) cross-protocol transfer experiment.

For each held-out trial T:
  1. Train transformer_cpm on the other 3 trials, with vs without protocol encoder.
  2. Evaluate on T's val set.
  3. Compare with-protocol vs without-protocol gain on T (the held-out trial).

8 runs total (4 hold-outs × 2 protocol settings) on RTX 4090, ~7 min each = ~1 hour.

After completion, prints summary table:

  hold-out  | with_proto val | without_proto val | delta (lower=better with proto)
  BC1       | ...
  BC2       | ...
  COLO      | ...
  PROSTATE  | ...
"""
import subprocess, json, sys
from pathlib import Path

ALL_TRIALS = ["BC1", "BC2", "COLO", "PROSTATE"]
EPOCHS = 30  # 30 epochs is plenty given v2 best was at epoch 17-19
BATCH = 64
SEED = 1

ROOT = Path(__file__).resolve().parent
PYTHON = "python"  # set to your interpreter if not on PATH


def run_one(held_out: str, use_protocol: bool, encoder_type: str = "tfidf") -> dict:
    train_trials = [t for t in ALL_TRIALS if t != held_out]
    if not use_protocol:
        proto_tag = "proto_off"
    else:
        proto_tag = f"proto_on_{encoder_type}"
    run_name = f"e3_LOTO_{held_out}_{proto_tag}"
    cmd = [
        PYTHON, "train_base.py",
        "--model", "transformer_cpm",
        "--epochs", str(EPOCHS),
        "--device", "cuda",
        "--batch_size", str(BATCH),
        "--seed", str(SEED),
        "--trials", *train_trials,
        "--train_trials", *train_trials,
        "--eval_held_out", held_out,
        "--run_name", run_name,
    ]
    if use_protocol:
        cmd += ["--use_protocol", "--protocol_encoder_type", encoder_type]
    print(f"\n>>> RUN {run_name}: train on {train_trials}, eval held-out {held_out}, protocol={use_protocol}")
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        print(f"FAILED: {res.stderr[-500:]}")
        return {"held_out": held_out, "use_protocol": use_protocol, "error": res.stderr[-500:]}
    # Read held_out eval json
    eval_path = ROOT / "runs" / run_name / "held_out_eval.json"
    if eval_path.exists():
        return {"held_out": held_out, "use_protocol": use_protocol, "run_name": run_name,
                **json.load(open(eval_path))}
    return {"held_out": held_out, "use_protocol": use_protocol, "run_name": run_name, "error": "no eval json"}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["tfidf", "structured", "clinical_bert", "both", "all3"],
                    default="structured",
                    help="Which protocol encoder to test")
    args = ap.parse_args()
    if args.encoder == "both":
        encoders_to_test = ["tfidf", "structured"]
    elif args.encoder == "all3":
        encoders_to_test = ["tfidf", "structured", "clinical_bert"]
    else:
        encoders_to_test = [args.encoder]

    results = []
    for held_out in ALL_TRIALS:
        # Off-protocol baseline once per hold-out
        r = run_one(held_out, use_protocol=False)
        results.append(r)
        print(f"   -> {r.get('metrics', {}).get('loss', 'ERR')}")
        for enc in encoders_to_test:
            r = run_one(held_out, use_protocol=True, encoder_type=enc)
            results.append(r)
            print(f"   -> {r.get('metrics', {}).get('loss', 'ERR')}")

    # Save raw results
    suffix = "_".join(encoders_to_test)
    out_path = ROOT / "runs" / f"e3_loto_results_{suffix}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nRaw results saved: {out_path}")

    # Summary table per encoder
    print("\n=== E3 LOTO summary ===")
    by_holdout = {}
    for r in results:
        ho = r["held_out"]
        by_holdout.setdefault(ho, {})
        if r.get("metrics"):
            run_name = r.get("run_name", "")
            if not r["use_protocol"]:
                by_holdout[ho]["off"] = r["metrics"]["loss"]
            elif "structured" in run_name:
                by_holdout[ho]["structured"] = r["metrics"]["loss"]
            else:
                by_holdout[ho]["tfidf"] = r["metrics"]["loss"]

    cols = ["off"] + encoders_to_test
    header = f"{'Hold-out':<10} | " + " | ".join(f"{c:>10}" for c in cols)
    deltas_header = " | ".join(f"Δ_{enc:>8}" for enc in encoders_to_test)
    print(header + " | " + deltas_header)
    print("-" * len(header + " | " + deltas_header))
    for ho in ALL_TRIALS:
        d = by_holdout.get(ho, {})
        vals = [d.get(c) for c in cols]
        deltas = [(d.get(enc) - d.get("off")) if (d.get(enc) is not None and d.get("off") is not None) else None
                   for enc in encoders_to_test]
        row = " | ".join(f"{v:>10.4f}" if v is not None else f"{'--':>10}" for v in vals)
        drow = " | ".join(f"{v:+10.4f}" if v is not None else f"{'--':>10}" for v in deltas)
        print(f"{ho:<10} | {row} | {drow}")
    print("\nLower val on held-out trial = model generalizes better.")
    print("Negative Δ = protocol encoder HELPS cross-trial transfer relative to no-protocol.")


if __name__ == "__main__":
    main()
