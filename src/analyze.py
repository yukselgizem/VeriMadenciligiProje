"""Post-hoc ES, G kazancı, özet tablolar ve grafikler."""
import argparse
import glob
import os

import pandas as pd


def load_results(results_dir):
    files = sorted(f for f in glob.glob(os.path.join(results_dir, "*.csv"))
                   if not os.path.basename(f).startswith("summary_"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df.drop_duplicates(subset=["seed", "noise_rate", "strategy", "epoch"], keep="last")


def per_run_summary(df):
    """Koşu başına: ES epoch'u (gürültülü val F1 en yüksek, eşitlikte en erken),
    ES'deki ve son epoch'taki temiz test F1, G = ES - son."""
    out = []
    for (seed, rate, strat), g in df.groupby(["seed", "noise_rate", "strategy"]):
        g = g.sort_values("epoch").reset_index(drop=True)
        best = g.loc[g["noisy_val_f1"].idxmax()]  # idxmax ilk (en erken) maksimumu verir
        last = g.iloc[-1]
        out.append({"seed": seed, "noise_rate": rate, "strategy": strat,
                    "es_epoch": int(best["epoch"]), "last_epoch": int(last["epoch"]),
                    "test_f1_es": best["clean_test_f1"], "test_f1_last": last["clean_test_f1"],
                    "G": best["clean_test_f1"] - last["clean_test_f1"],
                    "final_train_acc": last["noisy_train_acc"]})
    return pd.DataFrame(out)


def aggregate(runs):
    agg = runs.groupby(["strategy", "noise_rate"]).agg(
        n_seeds=("seed", "nunique"),
        G_mean=("G", "mean"), G_std=("G", "std"),
        f1_last_mean=("test_f1_last", "mean"), f1_last_std=("test_f1_last", "std"),
        f1_es_mean=("test_f1_es", "mean"), f1_es_std=("test_f1_es", "std"),
        es_epoch_mean=("es_epoch", "mean"),
        train_acc_mean=("final_train_acc", "mean")).reset_index()
    # delta F1: gürültüsüz (0) son-epoch temiz test F1'ine göre düşüş
    base = agg[agg.noise_rate == 0].set_index("strategy")["f1_last_mean"]
    agg["delta_f1"] = agg["strategy"].map(base) - agg["f1_last_mean"]
    return agg


def make_plots(df, agg, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(fig_dir, exist_ok=True)
    iter_strats = [s for s in ("finetune", "frozen_linear") if s in agg.strategy.unique()]

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for s in iter_strats:
        a = agg[agg.strategy == s]
        ax.errorbar(a.noise_rate * 100, a.G_mean, yerr=a.G_std.fillna(0), marker="o",
                    capsize=2, label=s)
    ax.set_xlabel("Noise rate (%)")
    ax.set_ylabel("G (ES gain, test F1)")
    ax.legend()
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"G_vs_noise.{ext}"), dpi=200)
    plt.close(fig)

    for s in iter_strats:
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        sub = df[df.strategy == s].groupby(["noise_rate", "epoch"])["clean_test_f1"].mean().reset_index()
        for r, g in sub.groupby("noise_rate"):
            ax.plot(g.epoch, g.clean_test_f1, marker=".", label=f"{int(r * 100)}%")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Clean test F1")
        ax.set_title(s)
        ax.legend(title="noise", fontsize=7)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(fig_dir, f"curves_{s}.{ext}"), dpi=200)
        plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results")
    p.add_argument("--fig_dir", default="report/figs")
    a = p.parse_args(argv)
    df = load_results(a.results_dir)
    runs = per_run_summary(df)
    agg = aggregate(runs)
    runs.to_csv(os.path.join(a.results_dir, "summary_runs.csv"), index=False)
    agg.to_csv(os.path.join(a.results_dir, "summary_agg.csv"), index=False)
    make_plots(df, agg, a.fig_dir)
    pd.set_option("display.width", 200)
    print(agg.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
