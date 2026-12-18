"""Simetrik etiket gürültüsü. Yalnızca train ve val'e uygulanır; test dokunulmaz."""
import numpy as np


def apply_symmetric_noise(labels, rate, num_classes, seed):
    """Tam olarak round(rate*n) örneğin etiketini, doğru sınıf dışındaki
    sınıflardan birine eşit olasılıkla çevirir. Girdi değiştirilmez; seed'e bağlı."""
    labels = np.asarray(labels)
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate [0, 1] aralığında olmalı")
    if num_classes < 2:
        raise ValueError("num_classes >= 2 olmalı")
    rng = np.random.default_rng(seed)
    noisy = labels.copy()
    n_flip = int(round(rate * len(labels)))
    if n_flip == 0:
        return noisy
    flip_idx = rng.choice(len(labels), size=n_flip, replace=False)
    # 1..K-1 arası ofset: doğru sınıfa asla düşmez, diğerleri eşit olasılıklı
    offsets = rng.integers(1, num_classes, size=n_flip)
    noisy[flip_idx] = (labels[flip_idx] + offsets) % num_classes
    return noisy


def add_noise_to_splits(train_y, val_y, test_y, rate, num_classes, seed):
    """Train ve val'i gürültüler (farklı alt-seed'lerle); test aynen döner."""
    noisy_train = apply_symmetric_noise(train_y, rate, num_classes, seed=(seed, 0))
    noisy_val = apply_symmetric_noise(val_y, rate, num_classes, seed=(seed, 1))
    return noisy_train, noisy_val, np.asarray(test_y)
