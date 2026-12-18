"""Mekanizma analizi: ezberleme ve temiz-doğrulama ED üst sınırı.

Ana deneyle (src/run.py) aynı veri, gürültü ve seed'leri kullanır; ana CSV'ye dokunmaz,
results/mechanism.csv'ye yazar. Her epoch sonunda (eval modunda) eğitim kümesi üzerinde:
  acc_unflipped_noisy : çevrilmemiş örneklerde doğruluk (gürültülü = gerçek etiket)
  memorized           : çevrilmiş örneklerde GÜRÜLTÜLÜ (yanlış) etikete uyum oranı
  acc_flipped_true    : çevrilmiş örneklerde GERÇEK etikete doğruluk
ve ayrıca temiz doğrulama F1'i (clean_val_f1) kaydedilir.
Biten (seed, noise_rate, strategy) koşuları atlanır.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from src import models
from src.data import NUM_CLASSES, load_ag_news
from src.models import macro_f1
from src.noise import add_noise_to_splits

COLS = ["seed", "noise_rate", "strategy", "epoch", "noisy_val_f1", "clean_val_f1",
        "clean_test_f1", "acc_unflipped_noisy", "memorized", "acc_flipped_true"]


def _train_stats(pred, true_y, noisy_y):
    flipped = noisy_y != true_y
    out = {"acc_unflipped_noisy": float((pred[~flipped] == noisy_y[~flipped]).mean())}
    if flipped.any():
        out["memorized"] = float((pred[flipped] == noisy_y[flipped]).mean())
        out["acc_flipped_true"] = float((pred[flipped] == true_y[flipped]).mean())
    else:
        out["memorized"] = out["acc_flipped_true"] = float("nan")
    return out


def finetune_with_stats(tr_x, true_tr, noisy_tr, va_x, true_va, noisy_va, te_x, te_y,
                        epochs, seed, device, batch_size=32, lr=2e-5):
    """models.run_finetune ile aynı eğitim; yalnızca ek ölçümler var."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    tok = AutoTokenizer.from_pretrained(models.MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        models.MODEL_NAME, num_labels=NUM_CLASSES).to(dev)

    def enc(t):
        e = tok(list(t), truncation=True, max_length=models.MAX_LEN, padding="max_length",
                return_tensors="pt")
        return e["input_ids"], e["attention_mask"]

    tr_ids, tr_m = enc(tr_x)
    va_ids, va_m = enc(va_x)
    te_ids, te_m = enc(te_x)
    ytr = torch.as_tensor(noisy_tr, dtype=torch.long)

    def predict(ids, m):
        model.eval()
        out = []
        with torch.no_grad(), torch.autocast("cuda", enabled=use_amp):
            for i in range(0, len(ids), 256):
                out.append(model(input_ids=ids[i:i + 256].to(dev),
                                 attention_mask=m[i:i + 256].to(dev)).logits.argmax(1).cpu())
        return torch.cat(out).numpy()

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(ytr), generator=gen)
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            with torch.autocast("cuda", enabled=use_amp):
                logits = model(input_ids=tr_ids[idx].to(dev),
                               attention_mask=tr_m[idx].to(dev)).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), ytr[idx].to(dev))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        pv = predict(va_ids, va_m)
        row = {"epoch": ep,
               "noisy_val_f1": macro_f1(noisy_va, pv),
               "clean_val_f1": macro_f1(true_va, pv),
               "clean_test_f1": macro_f1(te_y, predict(te_ids, te_m))}
        row.update(_train_stats(predict(tr_ids, tr_m), true_tr, noisy_tr))
        rows.append(row)
    del model, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return rows


def frozen_with_stats(emb, true_tr, noisy_tr, true_va, noisy_va, te_y, epochs, seed, device,
                      batch_size=32, lr=1e-3):
    """models.run_frozen_linear ile aynı eğitim; yalnızca ek ölçümler var."""
    import torch

    torch.manual_seed(seed)
    dev = torch.device(device)
    xtr, xva, xte = (torch.as_tensor(emb[k], dtype=torch.float32, device=dev)
                     for k in ("train", "val", "test"))
    ytr = torch.as_tensor(noisy_tr, dtype=torch.long, device=dev)
    lin = torch.nn.Linear(xtr.shape[1], NUM_CLASSES).to(dev)
    opt = torch.optim.Adam(lin.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(ytr), generator=gen).to(dev)
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            loss = torch.nn.functional.cross_entropy(lin(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            pv, pt, ptr = (lin(x).argmax(1).cpu().numpy() for x in (xva, xte, xtr))
        row = {"epoch": ep,
               "noisy_val_f1": macro_f1(noisy_va, pv),
               "clean_val_f1": macro_f1(true_va, pv),
               "clean_test_f1": macro_f1(te_y, pt)}
        row.update(_train_stats(ptr, true_tr, noisy_tr))
        rows.append(row)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--noise_rates", type=float, nargs="+", default=[0.2, 0.4, 0.6])
    p.add_argument("--strategies", nargs="+", default=["frozen_linear", "finetune"])
    p.add_argument("--out", default="results/mechanism.csv")
    p.add_argument("--cache_dir", default=".cache")
    a = p.parse_args(argv)

    import torch
    from src.run import get_embeddings

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr_x, tr_y, va_x, va_y, te_x, te_y = load_ag_news(max_samples=a.max_samples)
    emb = {}
    if "frozen_linear" in a.strategies:
        tag = f"n{a.max_samples or 'full'}"
        emb = {k: get_embeddings(v, f"{tag}_{k}", a.cache_dir, device)
               for k, v in (("train", tr_x), ("val", va_x), ("test", te_x))}
    done = set()
    if os.path.exists(a.out):
        d = pd.read_csv(a.out, usecols=["seed", "noise_rate", "strategy"]).drop_duplicates()
        done = {(int(s), round(float(r), 6), st) for s, r, st in d.itertuples(index=False)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for seed in a.seeds:
        for rate in a.noise_rates:
            ntr, nva, _ = add_noise_to_splits(tr_y, va_y, te_y, rate, NUM_CLASSES, seed)
            for strat in a.strategies:
                if (seed, round(rate, 6), strat) in done:
                    print(f"skip {seed} {rate} {strat}", flush=True)
                    continue
                t0 = time.time()
                if strat == "finetune":
                    rows = finetune_with_stats(tr_x, tr_y, ntr, va_x, va_y, nva, te_x, te_y,
                                               a.epochs, seed, device)
                else:
                    rows = frozen_with_stats(emb, tr_y, ntr, va_y, nva, te_y, a.epochs, seed,
                                             device)
                df = pd.DataFrame([{"seed": seed, "noise_rate": rate, "strategy": strat, **r}
                                   for r in rows])[COLS]
                df.to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False)
                print(f"done seed={seed} rate={rate} {strat} "
                      f"memorized@last={rows[-1]['memorized']:.3f} ({time.time()-t0:.0f}s)",
                      flush=True)


if __name__ == "__main__":
    main()
