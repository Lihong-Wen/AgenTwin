"""
P0#1: E1 multi-seed.

5 seeds x 6 methods = 30 GPU runs at 50 epochs each (with early stopping, may stop earlier).

Methods:
  - twin_repro            (KDD'23, 110k VAE+kNN+CPM)
  - ehrpd_repro           (KDD'24, 210k diffusion+GRU+catalyst)
  - capmatch_110k         (TransformerCPM d_model=56, n_layers=2, no_cpm)
  - capmatch_210k         (TransformerCPM d_model=80, n_layers=2, no_cpm)
  - agentwin_no_cpm       (TransformerCPM d_model=128, n_layers=4, no_cpm) -- headline
  - agentwin_with_cpm     (TransformerCPM d_model=128, n_layers=4, +cpm)

Output: runs/e1_multiseed/results.json + per-run dirs.
Bootstrap CI computed against best val loss across 5000 resamples.
"""
import subprocess, json, statistics, csv, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = "python"  # set to your interpreter if not on PATH
SEEDS = [1, 2, 3, 4, 5]   # extended from 3 -> 5 for tighter bootstrap CIs (P0)
EPOCHS = 50
BATCH = 64
PATIENCE = 10             # early-stop patience (epochs); 0 disables. Avoids the overfit tail
                          # seen on AgenTwin runs (best ~ep20, last ~ep50).
SKIP_EXISTING = True      # skip a (method, seed) if its metrics.csv already exists

METHODS = [
    {"name": "twin_repro",          "model": "twin_repro",      "extra": []},
    {"name": "ehrpd_repro",         "model": "ehrpd_repro",     "extra": []},
    {"name": "capmatch_110k",       "model": "transformer_cpm", "extra": ["--d_model","56","--n_layers","2","--n_heads","4","--no_cpm"]},
    {"name": "capmatch_210k",       "model": "transformer_cpm", "extra": ["--d_model","80","--n_layers","2","--n_heads","4","--no_cpm"]},
    {"name": "agentwin_no_cpm",     "model": "transformer_cpm", "extra": ["--no_cpm"]},
    {"name": "agentwin_with_cpm",   "model": "transformer_cpm", "extra": []},
]


def run_one(method, seed):
    name = method["name"]
    run_name = f"e1ms_{name}_seed{seed}"
    p = ROOT / "runs" / run_name / "metrics.csv"
    # Resume-safe: skip if already trained
    if SKIP_EXISTING and p.exists():
        print(f">>> SKIP {run_name} (metrics.csv exists)", flush=True)
        best = float("inf")
        for r in csv.DictReader(open(p)):
            if r["split"] == "val":
                v = float(r["loss"])
                if v < best: best = v
        return {"method": name, "seed": seed, "run_name": run_name, "best_val": best, "status": "skipped"}
    cmd = [
        PYTHON, "train_base.py",
        "--model", method["model"],
        "--epochs", str(EPOCHS), "--device", "cuda", "--batch_size", str(BATCH),
        "--patience", str(PATIENCE),
        "--seed", str(seed), "--run_name", run_name,
    ] + method["extra"]
    print(f">>> {run_name}", flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        return {"method": name, "seed": seed, "run_name": run_name, "error": res.stderr[-500:]}
    best = float("inf")
    if p.exists():
        for r in csv.DictReader(open(p)):
            if r["split"] == "val":
                v = float(r["loss"])
                if v < best: best = v
    return {"method": name, "seed": seed, "run_name": run_name, "best_val": best}


def bootstrap_ci(values, n_iter=5000, alpha=0.05):
    if len(values) < 2: return (None, None, None)
    rng = random.Random(0)
    means = []
    for _ in range(n_iter):
        s = [rng.choice(values) for _ in values]
        means.append(sum(s) / len(s))
    means.sort()
    lo = means[int(n_iter * alpha / 2)]
    hi = means[int(n_iter * (1 - alpha / 2))]
    return (sum(values) / len(values), lo, hi)


def paired_bootstrap_diff(a, b, n_iter=5000, alpha=0.05):
    """For paired (same seed) values a vs b, estimate mean(a-b) CI."""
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
    for method in METHODS:
        for seed in SEEDS:
            r = run_one(method, seed)
            results.append(r)
            print(f"   -> best_val: {r.get('best_val', 'ERR')}", flush=True)
    out_dir = ROOT / "runs" / "e1_multiseed"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "results.json", "w") as f: json.dump(results, f, indent=2)

    # Aggregate per method
    by_method = {}
    for r in results:
        if "best_val" in r:
            by_method.setdefault(r["method"], []).append(r["best_val"])

    print("\n=== E1 multi-seed summary (3 seeds, bootstrap 95% CI) ===")
    print(f"{'method':<22s} | {'mean':>7s} {'std':>6s} | {'CI_lo':>7s} {'CI_hi':>7s} | n_seed")
    print("-" * 80)
    summary = {}
    for name, vals in by_method.items():
        mean, lo, hi = bootstrap_ci(vals)
        std = statistics.stdev(vals) if len(vals) > 1 else 0.0
        print(f"{name:<22s} | {mean:>7.4f} {std:>6.4f} | {lo:>7.4f} {hi:>7.4f} | {len(vals)}")
        summary[name] = {"vals": vals, "mean": mean, "std": std, "ci_lo": lo, "ci_hi": hi}

    # Paired diffs vs TWIN, vs EHRPD
    print("\n=== Paired Δ (vs TWIN-repro) seed-aligned bootstrap CI ===")
    print(f"{'method':<22s} | {'mean Δ':>8s} | {'CI_lo':>7s} {'CI_hi':>7s}")
    if "twin_repro" in by_method and len(by_method["twin_repro"]) == len(SEEDS):
        twin_vals = by_method["twin_repro"]
        for name, vals in by_method.items():
            if name == "twin_repro" or len(vals) != len(twin_vals): continue
            d, lo, hi = paired_bootstrap_diff(vals, twin_vals)
            print(f"{name:<22s} | {d:>+8.4f} | {lo:>+7.4f} {hi:>+7.4f}")
            summary[name]["delta_vs_twin"] = {"mean": d, "ci_lo": lo, "ci_hi": hi}

    print("\n=== Paired Δ (vs EHRPD-repro) ===")
    print(f"{'method':<22s} | {'mean Δ':>8s} | {'CI_lo':>7s} {'CI_hi':>7s}")
    if "ehrpd_repro" in by_method and len(by_method["ehrpd_repro"]) == len(SEEDS):
        ehrpd_vals = by_method["ehrpd_repro"]
        for name, vals in by_method.items():
            if name == "ehrpd_repro" or len(vals) != len(ehrpd_vals): continue
            d, lo, hi = paired_bootstrap_diff(vals, ehrpd_vals)
            print(f"{name:<22s} | {d:>+8.4f} | {lo:>+7.4f} {hi:>+7.4f}")
            summary[name]["delta_vs_ehrpd"] = {"mean": d, "ci_lo": lo, "ci_hi": hi}

    with open(out_dir / "summary.json", "w") as f: json.dump(summary, f, indent=2)
    print(f"\nSaved to {out_dir}/")


if __name__ == "__main__":
    main()
