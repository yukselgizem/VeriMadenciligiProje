import numpy as np
import pytest

from src.data import stratified_split
from src.noise import add_noise_to_splits, apply_symmetric_noise

K = 4


def _labels(n=2000, seed=123):
    return np.random.default_rng(seed).integers(0, K, size=n)


@pytest.mark.parametrize("rate", [0.0, 0.2, 0.4, 0.6])
def test_actual_noise_rate(rate):
    y = _labels()
    noisy = apply_symmetric_noise(y, rate, K, seed=0)
    assert np.mean(noisy != y) == pytest.approx(rate, abs=1e-9)


def test_flips_go_to_other_classes_roughly_uniform():
    y = np.zeros(30000, dtype=int)
    noisy = apply_symmetric_noise(y, 0.6, K, seed=1)
    flipped = noisy[noisy != 0]
    counts = np.bincount(flipped, minlength=K)
    assert counts[0] == 0
    assert counts[1:].min() / counts[1:].max() > 0.9


def test_input_not_mutated():
    y = _labels()
    y0 = y.copy()
    apply_symmetric_noise(y, 0.4, K, seed=0)
    assert np.array_equal(y, y0)


def test_seed_reproducible_and_different():
    y = _labels()
    a = apply_symmetric_noise(y, 0.4, K, seed=0)
    b = apply_symmetric_noise(y, 0.4, K, seed=0)
    c = apply_symmetric_noise(y, 0.4, K, seed=1)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_test_set_untouched():
    ytr, yva, yte = _labels(800, 1), _labels(200, 2), _labels(500, 3)
    yte0 = yte.copy()
    ntr, nva, nte = add_noise_to_splits(ytr, yva, yte, 0.6, K, seed=0)
    assert np.array_equal(nte, yte0) and np.array_equal(yte, yte0)
    assert np.mean(ntr != ytr) == pytest.approx(0.6)
    assert np.mean(nva != yva) == pytest.approx(0.6)


def test_stratified_split_sizes_and_balance():
    y = np.repeat(np.arange(K), 5000)
    x = np.array([f"t{i}" for i in range(len(y))], dtype=object)
    xtr, ytr, xva, yva = stratified_split(x, y)
    assert len(ytr) == 8000 and len(yva) == 2000
    assert set(xtr).isdisjoint(set(xva))
    assert np.bincount(ytr).tolist() == [2000] * K
    assert np.bincount(yva).tolist() == [500] * K
