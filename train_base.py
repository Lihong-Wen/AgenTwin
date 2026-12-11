"""
Training entry point for any BaseGenerator subclass.

Usage:
  python train_base.py --model mlp           --epochs 5
  python train_base.py --model transformer_cpm --epochs 5

Outputs:
  runs/{model}_{timestamp}/
      config.json
      train.log
      metrics.csv
      best.pt
"""
import argparse, json, time, csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model import (
    build_model, MODEL_REGISTRY,
    VisitSequenceDataset, collate_visit_seq,
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODEL_REGISTRY.keys()), default="transformer_cpm")
    ap.add_argument("--trials", nargs="+", default=["BC1", "BC2", "COLO", "PROSTATE"],
                    help="Trials to use for VAL+TEST (and TRAIN if --train_trials not set)")
    ap.add_argument("--train_trials", nargs="+", default=None,
                    help="Override TRAIN trials (used for E3 LOTO experiments). If not set, uses --trials.")
    ap.add_argument("--eval_held_out", default=None,
                    help="If set, additionally compute val_loss restricted to this single trial.")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--patience", type=int, default=0,
                    help="Early stopping patience in epochs (0 = disabled). If >0, "
                         "training stops after this many epochs without val_loss improvement.")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--use_protocol", action="store_true",
                    help="Enable protocol encoder (TransformerCPM only)")
    ap.add_argument("--protocol_encoder_type", choices=["tfidf", "structured", "clinical_bert"], default="tfidf",
                    help="Type of protocol encoder when --use_protocol is set")
    ap.add_argument("--no_cpm", action="store_true", help="Disable CPM auxiliary loss")
    ap.add_argument("--react_decoder", choices=["none", "mlp", "film"], default="none",
                    help="exp 3: treatment-conditioned reaction decoder feeding AE/grade/Conmed/Lab heads")
    ap.add_argument("--no_time", action="store_true", help="Zero out delta-day input")
    ap.add_argument("--d_model", type=int, default=128,
                    help="Transformer d_model (override for capacity-matched baselines)")
    ap.add_argument("--n_layers", type=int, default=4,
                    help="Transformer n_layers (override for capacity-matched baselines)")
    ap.add_argument("--n_heads", type=int, default=4,
                    help="Transformer n_heads (must divide d_model)")
    return ap.parse_args()


def run_epoch(model, dl, opt, device, train: bool):
    model.train(train)
    agg = {"loss": 0.0, "ae": 0.0, "conmed": 0.0, "tx": 0.0, "lab": 0.0, "dt": 0.0, "cpm": 0.0}
    n_batches = 0
    for batch in dl:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        if train:
            opt.zero_grad()
            preds = model(batch)
            losses = model.loss(batch, preds)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        else:
            with torch.no_grad():
                preds = model(batch)
                losses = model.loss(batch, preds)
        for k, v in losses.items():
            if k in agg:
                agg[k] += float(v.item() if hasattr(v, "item") else v)
        n_batches += 1
    return {k: v / max(n_batches, 1) for k, v in agg.items()}


def main():
    args = parse_args()
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name or f"{args.model}_{timestamp}"
    run_dir = Path(__file__).resolve().parent / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run dir: {run_dir}")

    # Save config
    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # Datasets
    train_trials = args.train_trials or args.trials
    print(f"\nBuilding datasets (train={train_trials}, val/test={args.trials}, seed={args.seed})...")
    train_ds = VisitSequenceDataset(train_trials, "train", seed=args.seed, max_len=args.max_len)
    val_ds   = VisitSequenceDataset(args.trials,  "val",   seed=args.seed, max_len=args.max_len)
    print(f"  train: {len(train_ds)} patients,  val: {len(val_ds)} patients")
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          collate_fn=collate_visit_seq, num_workers=0)
    val_dl   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                          collate_fn=collate_visit_seq, num_workers=0)
    # Optional held-out trial val set (E3 LOTO)
    held_out_dl = None
    if args.eval_held_out:
        ho_ds = VisitSequenceDataset([args.eval_held_out], "val", seed=args.seed, max_len=args.max_len)
        held_out_dl = DataLoader(ho_ds, batch_size=args.batch_size, shuffle=False,
                                 collate_fn=collate_visit_seq, num_workers=0)
        print(f"  HELD-OUT eval ({args.eval_held_out}): {len(ho_ds)} patients")

    # Model
    print(f"\nBuilding model: {args.model}")
    model_kwargs = {}
    if args.model == "transformer_cpm":
        model_kwargs.update({
            "use_protocol": args.use_protocol,
            "use_cpm": not args.no_cpm,
            "use_time": not args.no_time,
            "react_decoder": args.react_decoder,
            "protocol_encoder_type": args.protocol_encoder_type,
            "d_model": args.d_model,
            "n_layers": args.n_layers,
            "n_heads": args.n_heads,
        })
    model = build_model(args.model, **model_kwargs)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  total params: {n_params:,}")
    model = model.to(args.device)

    # Optimizer
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Train loop
    metrics_path = run_dir / "metrics.csv"
    best_val = float("inf")
    best_epoch = -1
    best_path = run_dir / "best.pt"
    log_path = run_dir / "train.log"
    epochs_since_improve = 0  # for early stopping

    keys = ["epoch", "split", "loss", "ae", "conmed", "tx", "lab", "dt", "cpm"]
    with open(metrics_path, "w", newline="") as f, open(log_path, "w") as logf:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for epoch in range(args.epochs):
            t0 = time.time()
            train_m = run_epoch(model, train_dl, opt, args.device, train=True)
            val_m   = run_epoch(model, val_dl,   opt, args.device, train=False)
            elapsed = time.time() - t0

            for split, m in [("train", train_m), ("val", val_m)]:
                row = {"epoch": epoch, "split": split}
                row.update({k: round(m[k], 5) for k in keys[2:]})
                writer.writerow(row)

            line = (f"epoch {epoch:>2} ({elapsed:.1f}s) | "
                    f"train loss={train_m['loss']:.4f} ae={train_m['ae']:.4f} cm={train_m['conmed']:.4f} "
                    f"tx={train_m['tx']:.4f} lab={train_m['lab']:.4f} dt={train_m['dt']:.4f} "
                    f"cpm={train_m['cpm']:.4f} | "
                    f"val loss={val_m['loss']:.4f} ae={val_m['ae']:.4f} cm={val_m['conmed']:.4f}")
            print(line)
            logf.write(line + "\n"); logf.flush()

            if val_m["loss"] < best_val:
                best_val = val_m["loss"]
                best_epoch = epoch
                epochs_since_improve = 0
                torch.save({
                    "epoch": epoch, "model_state_dict": model.state_dict(),
                    "val_loss": best_val, "config": vars(args),
                }, best_path)
            else:
                epochs_since_improve += 1

            if args.patience > 0 and epochs_since_improve >= args.patience:
                msg = f"Early stop at epoch {epoch} (patience={args.patience}, best={best_val:.4f} @ep{best_epoch})"
                print(msg)
                logf.write(msg + "\n")
                break

    print(f"\nDone. Best val loss = {best_val:.4f} @ epoch {best_epoch}")
    print(f"Run dir: {run_dir}")

    # Optional: load best ckpt and report held-out trial loss
    if held_out_dl is not None:
        ckpt = torch.load(best_path, map_location=args.device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        ho_m = run_epoch(model, held_out_dl, opt, args.device, train=False)
        print(f"\nHELD-OUT trial '{args.eval_held_out}' val (best ckpt):")
        print(f"  loss={ho_m['loss']:.4f} ae={ho_m['ae']:.4f} cm={ho_m['conmed']:.4f} "
              f"tx={ho_m['tx']:.4f} lab={ho_m['lab']:.4f} cpm={ho_m['cpm']:.4f}")
        with open(run_dir / "held_out_eval.json", "w") as f:
            json.dump({"held_out_trial": args.eval_held_out, "metrics": ho_m,
                       "best_epoch": ckpt["epoch"], "best_val_loss": ckpt["val_loss"]},
                      f, indent=2)


if __name__ == "__main__":
    main()
