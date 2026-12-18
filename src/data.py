"""AG News yükleme ve stratified bölme (gürültüden ÖNCE yapılır)."""
import numpy as np
from sklearn.model_selection import train_test_split

DATASET_NAME = "fancyzhx/ag_news"
NUM_CLASSES = 4
N_SUBSAMPLE = 10_000
N_TRAIN = 8_000
N_VAL = 2_000
SPLIT_SEED = 0  # bölme sabit; gürültü seed'i ayrıdır


def stratified_split(texts, labels, n_total=N_SUBSAMPLE, n_val=N_VAL, seed=SPLIT_SEED):
    """Stratified alt örnekleme (n_total) sonra train/val bölmesi (n_val val).

    Dönüş: (train_texts, train_labels, val_texts, val_labels)
    """
    texts = np.asarray(texts, dtype=object)
    labels = np.asarray(labels)
    if n_total < len(labels):
        idx, _ = train_test_split(
            np.arange(len(labels)), train_size=n_total, stratify=labels, random_state=seed
        )
    else:
        idx = np.arange(len(labels))
    tr, va = train_test_split(idx, test_size=n_val, stratify=labels[idx], random_state=seed)
    return texts[tr], labels[tr], texts[va], labels[va]


def load_ag_news(max_samples=None, seed=SPLIT_SEED):
    """AG News'ten (train_texts, train_y, val_texts, val_y, test_texts, test_y) döndürür.

    max_samples: hızlı deneme için alt örnek toplamı (train+val); test de orantılı kısılır.
    Test = resmi test seti (7600), gürültülenmez.
    """
    from datasets import load_dataset

    ds = load_dataset(DATASET_NAME)
    tr_x, tr_y = ds["train"]["text"], np.asarray(ds["train"]["label"])
    te_x, te_y = np.asarray(ds["test"]["text"], dtype=object), np.asarray(ds["test"]["label"])

    n_total, n_val = N_SUBSAMPLE, N_VAL
    if max_samples is not None and max_samples < n_total:
        n_total = max_samples
        n_val = max(NUM_CLASSES, int(round(max_samples * N_VAL / N_SUBSAMPLE)))
        n_test = max(NUM_CLASSES * 2, int(round(len(te_y) * max_samples / N_SUBSAMPLE)))
        keep, _ = train_test_split(np.arange(len(te_y)), train_size=min(n_test, len(te_y)),
                                   stratify=te_y, random_state=seed)
        te_x, te_y = te_x[keep], te_y[keep]

    xtr, ytr, xva, yva = stratified_split(tr_x, tr_y, n_total=n_total, n_val=n_val, seed=seed)
    return xtr, ytr, xva, yva, te_x, te_y
