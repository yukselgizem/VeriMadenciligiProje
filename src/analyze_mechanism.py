"""results/mechanism.csv'den: (a) ezberleme eğrileri, (b) gürültülü vs temiz doğrulama ile ED."""
import argparse
import os

import pandas as pd


def es_compare(df):
    """Koşu başına: gürültülü-val ve temiz-val ile seçilen epoch'ta temiz test F1, son epoch F1."""
    out = []
    for (seed, rate, strat), g in df.groupby(["seed", "noise_rate", "strategy"]):
        g = g.sort_values("epoch").reset_index(drop=True)
        last = g.iloc[-1].clean_test_f1
        en = g.loc[g.noisy_val_f1.idxmax()]
        ec = g.loc[g.clean_val_f1.idxmax()]
        out.append({"seed": seed, "noise_rate": rate, "strategy": strat,
                    "epoch_noisyval": int(en.epoch), "epoch_cleanval": int(ec.epoch),
                    "f1_last": last, "f1_es_noisyval": en.clean_test_f1,
                    "f1_es_cleanval": ec.clean_test_f1,
                    "G_noisyval": en.clean_test_f1 - last, "G_cleanval": ec.clean_test_f1 - last,
                    "memorized_last": g.iloc[-1].memorized})
    return pd.DataFrame(out)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="results/mechanism.csv")
    p.add_argument("--out_dir", default="results")
    p.add_argument("--fig_dir", default="report/figs")
    a = p.parse_args(argv)
    df = pd.read_csv(a.csv)
    runs = es_compare(df)
    agg = runs.groupby(["strategy", "noise_rate"]).agg(
        n=("seed", "nunique"),
        epoch_noisyval=("epoch_noisyval", "mean"), epoch_cleanval=("epoch_cleanval", "mean"),
        f1_last=("f1_last", "mean"), f1_es_noisyval=("f1_es_noisyval", "mean"),
        f1_es_cleanval=("f1_es_cleanval", "mean"),
        G_noisyval=("G_noisyval", "mean"), G_cleanval=("G_cleanval", "mean"),
        memorized_last=("memorized_last", "mean")).reset_index()
    agg.to_csv(os.path.join(a.out_dir, "mechanism_summary.csv"), index=False)
    pd.set_option("display.width", 220)
    print(agg.round(3).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(a.fig_dir, exist_ok=True)
    for strat in sorted(df.strategy.unique()):
        d = df[df.strategy == strat]
        rates = sorted(d.noise_rate.unique())
        fig, axs = plt.subplots(1, len(rates), figsize=(2.6 * len(rates), 2.6), sharey=True)
        axs = [axs] if len(rates) == 1 else axs
        for ax, r in zip(axs, rates):
            m = d[d.noise_rate == r].groupby("epoch")[
                ["acc_unflipped_noisy", "memorized", "acc_flipped_true"]].mean()
            ax.plot(m.index, m.acc_unflipped_noisy, marker=".", label="correct-label ex.: acc")
            ax.plot(m.index, m.memorized, marker=".", label="flipped ex.: memorized (noisy label)")
            ax.plot(m.index, m.acc_flipped_true, marker=".", ls="--",
                    label="flipped ex.: true-label acc")
            ax.set_title(f"{int(r * 100)}% noise", fontsize=9)
            ax.set_xlabel("Epoch")
        axs[0].set_ylabel("Train-set accuracy")
        axs[0].legend(fontsize=6)
        fig.suptitle(strat, fontsize=9)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(a.fig_dir, f"mechanism_{strat}.{ext}"), dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
