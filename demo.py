"""Canlı demo: gürültülü etiketlerde ince ayar vs. dondurulmuş+doğrusal vs. TF-IDF.

Tam deneyin (36 koşu) küçültülmüş hali; demo_data/ içindeki örnek veriyle çalışır,
internet gerekmez (distilbert-base-uncased yerel HF önbelleğinde olmalı).

  python demo.py                       # %40 gürültü, GPU varsa ince ayar dahil
  python demo.py --noise_rate 0.6
  python demo.py --skip_finetune       # yalnızca CPU ile hızlı gösterim
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

from src import models
from src.analyze import per_run_summary
from src.data import NUM_CLASSES
from src.noise import add_noise_to_splits


if hasattr(sys.stdout, "reconfigure"):  # Windows konsolunda Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def step(msg):
    print(f"\n=== {msg}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="demo_data")
    p.add_argument("--noise_rate", type=float, default=0.4)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip_finetune", action="store_true")
    p.add_argument("--out_dir", default="demo_out")
    a = p.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out_dir, exist_ok=True)

    step("1) Veri: örnek AG News (stratified bölme zaten yapılmış)")
    d = {k: pd.read_csv(os.path.join(a.data_dir, f"{k}.csv")) for k in ("train", "val", "test")}
    tr_x, tr_y = d["train"].text.values, d["train"].label.values
    va_x, va_y = d["val"].text.values, d["val"].label.values
    te_x, te_y = d["test"].text.values, d["test"].label.values
    print(f"train={len(tr_y)} val={len(va_y)} test={len(te_y)} | sınıf dağılımı (train): "
          f"{np.bincount(tr_y).tolist()} | cihaz: {device}")

    step(f"2) Simetrik gürültü (oran={a.noise_rate}, seed={a.seed}) — yalnızca train ve val")
    ntr, nva, nte = add_noise_to_splits(tr_y, va_y, te_y, a.noise_rate, NUM_CLASSES, a.seed)
    print(f"train'de gerçek gürültü oranı : {np.mean(ntr != tr_y):.3f}")
    print(f"val'de   gerçek gürültü oranı : {np.mean(nva != va_y):.3f}")
    print(f"test etiketleri değişti mi    : {not np.array_equal(nte, te_y)}  (False olmalı)")
    i = int(np.where(ntr != tr_y)[0][0])
    print(f"örnek çevrilmiş etiket: gerçek={tr_y[i]} -> gürültülü={ntr[i]} | \"{tr_x[i][:70]}...\"")

    all_rows = []

    def add(strategy, rows):
        for r in rows:
            all_rows.append({"seed": a.seed, "noise_rate": a.noise_rate,
                             "strategy": strategy, **r})

    step("3) baseline_tfidf (epoch yok)")
    rows = models.run_tfidf(tr_x, ntr, va_x, nva, te_x, te_y, seed=a.seed)
    add("baseline_tfidf", rows)
    print(f"temiz test F1 = {rows[0]['clean_test_f1']:.3f}")

    step("4) frozen_linear: DistilBERT dondurulur, embedding bir kez hesaplanır, tek Linear eğitilir")
    emb = {k: models.compute_embeddings(v, device=device)
           for k, v in (("train", tr_x), ("val", va_x), ("test", te_x))}
    rows = models.run_frozen_linear(emb["train"], ntr, emb["val"], nva, emb["test"], te_y,
                                    epochs=a.epochs, seed=a.seed, device=device)
    add("frozen_linear", rows)

    if not a.skip_finetune:
        step("5) finetune: tüm DistilBERT eğitilir, erken durdurma YOK, her epoch loglanır")
        rows = models.run_finetune(tr_x, ntr, va_x, nva, te_x, te_y, epochs=a.epochs,
                                   seed=a.seed, device=device)
        add("finetune", rows)

    df = pd.DataFrame(all_rows)
    step("6) Epoch bazlı sonuçlar (gürültülü val F1, temiz test F1)")
    ep = df[df.strategy != "baseline_tfidf"].pivot_table(
        index="epoch", columns="strategy", values=["noisy_val_f1", "clean_test_f1"])
    print(ep.round(3).to_string())

    step("7) Erken durdurma (post-hoc): gürültülü val F1'i en yüksek epoch")
    s = per_run_summary(df[df.strategy != "baseline_tfidf"])
    print(s[["strategy", "es_epoch", "test_f1_es", "test_f1_last", "G"]].round(3).to_string(index=False))
    print("\nG = ED'deki temiz test F1 - son epoch'taki temiz test F1."
          "\nBeklenti (hipotez): finetune'un G'si frozen_linear'dan büyük.")

    df.to_csv(os.path.join(a.out_dir, "demo_results.csv"), index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for st, g in df[df.strategy != "baseline_tfidf"].groupby("strategy"):
            ax.plot(g.epoch, g.clean_test_f1, marker="o", label=st)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Temiz test F1")
        ax.set_title(f"Gürültü %{int(a.noise_rate*100)}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(a.out_dir, "demo_curves.png"), dpi=150)
        print(f"\nGrafik: {a.out_dir}/demo_curves.png  |  CSV: {a.out_dir}/demo_results.csv")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
