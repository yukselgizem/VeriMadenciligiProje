"""Deney koşucusu. Biten (seed, noise_rate, strategy) koşuları results/*.csv'de bulunup atlanır."""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd

from src import models
from src.data import NUM_CLASSES, load_ag_news
from src.noise import add_noise_to_splits

COLS = ["seed", "noise_type", "noise_rate", "strategy", "epoch",
        "noisy_val_f1", "clean_test_f1", "noisy_train_acc"]
NOISE_TYPE = "symmetric"


def done_runs(out_dir):
    done = set()
    for f in glob.glob(os.path.join(out_dir, "*.csv")):
        try:
            df = pd.read_csv(f, usecols=["seed", "noise_rate", "strategy"])
        except (ValueError, pd.errors.EmptyDataError):
            continue
        done |= {(int(s), round(float(r), 6), st)
                 for s, r, st in df.drop_duplicates().itertuples(index=False)}
    return done


def append_rows(path, seed, rate, strategy, rows):
    df = pd.DataFrame([{"seed": seed, "noise_type": NOISE_TYPE, "noise_rate": rate,
                        "strategy": strategy, **r} for r in rows])[COLS]
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def get_embeddings(texts, name, cache_dir, device):
    path = os.path.join(cache_dir, f"emb_{name}.npy")
    if os.path.exists(path):
        return np.load(path)
    emb = models.compute_embeddings(texts, device=device)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(path, emb)
    return emb


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--max_samples", type=int, default=None, help="train+val toplamı (hızlı deneme)")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--noise_rates", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6])
    p.add_argument("--strategies", nargs="+",
                   default=["baseline_tfidf", "frozen_linear", "finetune"])
    p.add_argument("--out_dir", default="results")
    p.add_argument("--cache_dir", default=".cache")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--device", default=None)
    a = p.parse_args(argv)

    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out_dir, exist_ok=True)
    out_path = os.path.join(a.out_dir, "results.csv")
    tag = f"n{a.max_samples or 'full'}"

    tr_x, tr_y, va_x, va_y, te_x, te_y = load_ag_news(max_samples=a.max_samples)
    print(f"device={device} train={len(tr_y)} val={len(va_y)} test={len(te_y)}", flush=True)
    emb = {}
    if "frozen_linear" in a.strategies:
        emb = {k: get_embeddings(v, f"{tag}_{k}", a.cache_dir, device)
               for k, v in (("train", tr_x), ("val", va_x), ("test", te_x))}

    done = done_runs(a.out_dir)
    for seed in a.seeds:
        for rate in a.noise_rates:
            ntr, nva, _ = add_noise_to_splits(tr_y, va_y, te_y, rate, NUM_CLASSES, seed)
            for strat in a.strategies:
                if (seed, round(rate, 6), strat) in done:
                    print(f"skip seed={seed} rate={rate} {strat}", flush=True)
                    continue
                t0 = time.time()
                if strat == "baseline_tfidf":
                    rows = models.run_tfidf(tr_x, ntr, va_x, nva, te_x, te_y, seed=seed)
                elif strat == "frozen_linear":
                    rows = models.run_frozen_linear(
                        emb["train"], ntr, emb["val"], nva, emb["test"], te_y,
                        epochs=a.epochs, seed=seed, batch_size=a.batch_size, device=device)
                elif strat == "finetune":
                    rows = models.run_finetune(
                        tr_x, ntr, va_x, nva, te_x, te_y, epochs=a.epochs, seed=seed,
                        batch_size=a.batch_size, device=device)
                else:
                    raise ValueError(strat)
                append_rows(out_path, seed, rate, strat, rows)
                print(f"done seed={seed} rate={rate} {strat} "
                      f"final_test_f1={rows[-1]['clean_test_f1']:.4f} ({time.time()-t0:.0f}s)",
                      flush=True)


if __name__ == "__main__":
    main()
