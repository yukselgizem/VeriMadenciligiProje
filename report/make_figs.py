# -*- coding: utf-8 -*-
"""Rapor şekilleri: results/*.csv -> report/figs/main_results_{tr,en}.pdf (+png).

Üç panel: (a) son epoch temiz test F1, (b) ED ile temiz test F1, (c) ED kazancı G.
Çizgi = 3 seed ortalaması; dikey çubuk = seed min-maks; (c)'de noktalar tek tek seed'ler.
Kullanım (proje kökünden):  python report/make_figs.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
runs = pd.read_csv(os.path.join(ROOT, "results", "summary_runs.csv"))
mech = pd.read_csv(os.path.join(ROOT, "results", "mechanism.csv"))
msum = pd.read_csv(os.path.join(ROOT, "results", "mechanism_summary.csv"))
OUT = os.path.join(ROOT, "report", "figs")
RATES = [0.0, 0.2, 0.4, 0.6]
COL = {"finetune": "#257de0", "frozen_linear": "#f47230", "baseline_tfidf": "#00b894"}
LBL = {"finetune": "finetune", "frozen_linear": "frozen_linear", "baseline_tfidf": "TF-IDF"}
TXT = {
    "en": dict(noise="Noise rate (%)", f1="Clean-test macro-F1", g="ES gain $G$",
               t=["(a) Last epoch (no ES)", "(b) With ES (noisy val.)", "(c) ES gain $G$"]),
    "tr": dict(noise="Gürültü oranı (%)", f1="Temiz test makro-F1", g="ED kazancı $G$",
               t=["(a) Son epoch (ED yok)", "(b) ED ile (gürültülü val.)", "(c) ED kazancı $G$"]),
}


def num(lang, v, d=3):
    t = f"{v:.{d}f}"
    return t.replace(".", ",") if lang == "tr" else t


def comma(ax, lang):
    if lang == "tr":
        f = FuncFormatter(lambda v, p: f"{v:g}".replace(".", ","))
        ax.yaxis.set_major_formatter(f)


def vals(s, r, c):
    d = runs[(runs.strategy == s) & np.isclose(runs.noise_rate, r)].sort_values("seed")
    return d[c].values


def main():
    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42})
    for lang, t in TXT.items():
        fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.25))
        x = np.array(RATES) * 100
        for ax, col, ttl in zip(axs[:2], ("test_f1_last", "test_f1_es"), t["t"][:2]):
            for s in ("baseline_tfidf", "frozen_linear", "finetune"):
                m = np.array([vals(s, r, col).mean() for r in RATES])
                lo = np.array([vals(s, r, col).min() for r in RATES])
                hi = np.array([vals(s, r, col).max() for r in RATES])
                ax.vlines(x, lo, hi, color=COL[s], lw=1.2, alpha=0.55)
                ax.plot(x, m, "-o", color=COL[s], ms=3.4, lw=1.4, label=LBL[s], mec="white", mew=0.7)
                ax.annotate(num(lang, m[-1]), (x[-1], m[-1]), xytext=(4, -2), textcoords="offset points",
                            fontsize=6.5)
            ax.set_ylim(0.38, 0.95)
            ax.set_title(ttl, fontsize=7.8)
            ax.set_xlabel(t["noise"])
            ax.set_xticks(x)
            ax.set_xlim(-6, 74)
            ax.grid(axis="y", lw=0.4, color="#e7e7e7")
            comma(ax, lang)
        axs[0].set_ylabel(t["f1"])
        axs[1].legend(fontsize=6.5, frameon=False, loc="lower left")
        ax = axs[2]
        for s in ("frozen_linear", "finetune"):
            g = np.array([vals(s, r, "G").mean() for r in RATES])
            for k in range(3):
                ax.plot(x + (k - 1) * 1.6, [vals(s, r, "G")[k] for r in RATES], "o", color=COL[s],
                        ms=2.4, alpha=0.5, mew=0)
            ax.plot(x, g, "-o", color=COL[s], ms=3.4, lw=1.4, label=LBL[s], mec="white", mew=0.7)
            ax.annotate(num(lang, g[-1]), (x[-1], g[-1]), xytext=(4, -2), textcoords="offset points",
                        fontsize=6.5)
        ax.set_ylim(-0.01, 0.5)
        ax.set_title(t["t"][2], fontsize=7.8)
        ax.set_xlabel(t["noise"])
        ax.set_ylabel(t["g"])
        ax.set_xticks(x)
        ax.set_xlim(-6, 74)
        ax.grid(axis="y", lw=0.4, color="#e7e7e7")
        ax.legend(fontsize=6.5, frameon=False, loc="upper left")
        comma(ax, lang)
        fig.tight_layout(pad=0.4, w_pad=0.9)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(OUT, f"main_results_{lang}.{ext}"), dpi=220)
        plt.close(fig)
        print("yazıldı:", os.path.join(OUT, f"main_results_{lang}.pdf"))


MT = {
    "en": dict(ep="Epoch", noise="Noise rate (%)", y="Share of flipped training examples",
               mem="fits the wrong (noisy) label", tru="predicts the true label",
               t=["(a) finetune, 40% noise", "(b) frozen_linear, 40% noise", "(c) Wrong-label fit (%), last epoch"]),
    "tr": dict(ep="Epoch", noise="Gürültü oranı (%)", y="Çevrilmiş eğitim örneklerinin payı",
               mem="yanlış (gürültülü) etikete uyuyor", tru="gerçek etikete doğru",
               t=["(a) finetune, %40 gürültü", "(b) frozen_linear, %40 gürültü", "(c) Son epoch, yanlış etikete uyum (%)"]),
}


def mech_figure():
    for lang, t in MT.items():
        fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.25), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
        for ax, strat, ttl in zip(axs[:2], ("finetune", "frozen_linear"), t["t"][:2]):
            d = mech[(mech.strategy == strat) & np.isclose(mech.noise_rate, 0.4)]
            for col, c, lab in (("memorized", COL["finetune"], t["mem"]), ("acc_flipped_true", "#666666", t["tru"])):
                g = d.groupby("epoch")[col]
                ax.fill_between(g.mean().index, g.min().values, g.max().values, color=c, alpha=0.13, lw=0)
                ax.plot(g.mean().index, g.mean().values, "-o", color=c, ms=2.8, lw=1.4, mec="white", mew=0.6, label=lab)
                ax.annotate(num(lang, g.mean().values[-1], 2), (8, g.mean().values[-1]), xytext=(3, -2),
                            textcoords="offset points", fontsize=6.5)
            ax.set_ylim(0, 1.32)
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_xlim(0.6, 9.4)
            ax.set_xticks(range(1, 9))
            ax.set_xlabel(t["ep"])
            ax.set_title(ttl, fontsize=7.8)
            ax.grid(axis="y", lw=0.4, color="#e7e7e7")
            comma(ax, lang)
        axs[0].set_ylabel(t["y"])
        axs[0].legend(fontsize=6.3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0), handlelength=1.6)
        ax = axs[2]
        w = 6.5
        for k, (strat, c) in enumerate((("finetune", COL["finetune"]), ("frozen_linear", COL["frozen_linear"]))):
            xs, vs = [], []
            for r in (0.2, 0.4, 0.6):
                v = float(msum[(msum.strategy == strat) & np.isclose(msum.noise_rate, r)].memorized_last.iloc[0])
                xs.append(r * 100 + (k - 0.5) * w)
                vs.append(v * 100)
            ax.bar(xs, vs, width=w - 0.8, color=c, label=LBL[strat])
            for x_, v_ in zip(xs, vs):
                ax.annotate(f"{v_:.0f}", (x_, v_), xytext=(0, 1.5), textcoords="offset points",
                            ha="center", fontsize=6.3)
        ax.set_ylim(0, 132)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xticks([20, 40, 60])
        ax.set_xlabel(t["noise"])
        ax.set_title(t["t"][2], fontsize=7.2)
        ax.grid(axis="y", lw=0.4, color="#e7e7e7")
        ax.legend(fontsize=6.3, frameon=False, loc="upper center", ncol=2, columnspacing=1.0, handlelength=1.2)
        fig.tight_layout(pad=0.4, w_pad=0.9)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(OUT, f"mech_{lang}.{ext}"), dpi=220)
        plt.close(fig)
        print("yazıldı:", os.path.join(OUT, f"mech_{lang}.pdf"))


if __name__ == "__main__":
    main()
    mech_figure()
