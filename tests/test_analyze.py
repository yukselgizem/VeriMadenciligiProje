import numpy as np
import pandas as pd

from src.analyze import aggregate, per_run_summary
from src.models import run_frozen_linear, run_tfidf


def _df():
    rows = []
    # val en iyi epoch 2 (0.9); son epoch 3'te test F1 düşmüş -> G = 0.8-0.6
    for ep, v, t in [(1, 0.5, 0.7), (2, 0.9, 0.8), (3, 0.6, 0.6)]:
        rows.append(dict(seed=0, noise_type="symmetric", noise_rate=0.4, strategy="finetune",
                         epoch=ep, noisy_val_f1=v, clean_test_f1=t, noisy_train_acc=0.5))
    return pd.DataFrame(rows)


def test_es_gain_posthoc():
    r = per_run_summary(_df()).iloc[0]
    assert r.es_epoch == 2 and r.last_epoch == 3
    assert np.isclose(r.G, 0.2)


def test_es_tie_picks_earliest():
    df = _df()
    df["noisy_val_f1"] = 0.9
    assert per_run_summary(df).iloc[0].es_epoch == 1


def test_aggregate_columns():
    agg = aggregate(per_run_summary(_df()))
    assert {"G_mean", "delta_f1", "f1_last_mean"} <= set(agg.columns)


def test_frozen_linear_learns_synthetic():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)
    x = rng.normal(size=(400, 16)) + np.eye(4)[y].repeat(4, axis=1) * 3
    rows = run_frozen_linear(x[:300], y[:300], x[300:350], y[300:350], x[350:], y[350:],
                             epochs=30, seed=0)
    assert len(rows) == 30 and rows[-1]["clean_test_f1"] > 0.9


def test_tfidf_single_row():
    x = ["sports game team win"] * 20 + ["stock market money bank"] * 20
    y = np.array([0] * 20 + [1] * 20)
    rows = run_tfidf(x, y, x, y, x, y)
    assert len(rows) == 1 and rows[0]["clean_test_f1"] > 0.9
