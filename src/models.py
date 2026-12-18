"""Üç strateji: finetune, frozen_linear, baseline_tfidf.

Her fonksiyon satır sözlüklerinin listesini döndürür:
  epoch, noisy_val_f1, clean_test_f1, noisy_train_acc
(tfidf için tek satır, epoch=0.)  noisy_train_acc, GÜRÜLTÜLÜ train etiketlerine göre
doğruluktur (ezberleme göstergesi). F1 = macro-F1.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 128


def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, average="macro"))


def _row(epoch, val_f1, test_f1, train_acc):
    return {"epoch": epoch, "noisy_val_f1": val_f1, "clean_test_f1": test_f1,
            "noisy_train_acc": train_acc}


# ---------------------------------------------------------------- tfidf
def run_tfidf(tr_x, tr_y, va_x, va_y, te_x, te_y, seed=0):
    vec = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), sublinear_tf=True)
    xtr = vec.fit_transform(tr_x)
    clf = LogisticRegression(max_iter=1000, random_state=seed).fit(xtr, tr_y)
    return [_row(0,
                 macro_f1(va_y, clf.predict(vec.transform(va_x))),
                 macro_f1(te_y, clf.predict(vec.transform(te_x))),
                 float(np.mean(clf.predict(xtr) == tr_y)))]


# ------------------------------------------------------- frozen + linear
def run_frozen_linear(emb_tr, tr_y, emb_va, va_y, emb_te, te_y, epochs=8, seed=0,
                      batch_size=32, lr=1e-3, device="cpu"):
    """emb_*: önceden hesaplanmış (n, d) mean-pooled embedding dizileri."""
    import torch

    torch.manual_seed(seed)
    dev = torch.device(device)
    xtr = torch.as_tensor(emb_tr, dtype=torch.float32, device=dev)
    ytr = torch.as_tensor(tr_y, dtype=torch.long, device=dev)
    xva = torch.as_tensor(emb_va, dtype=torch.float32, device=dev)
    xte = torch.as_tensor(emb_te, dtype=torch.float32, device=dev)
    n_classes = int(max(np.max(tr_y), np.max(va_y), np.max(te_y))) + 1
    lin = torch.nn.Linear(xtr.shape[1], n_classes).to(dev)
    opt = torch.optim.Adam(lin.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for ep in range(1, epochs + 1):
        lin.train()
        perm = torch.randperm(len(ytr), generator=gen).to(dev)
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            loss = torch.nn.functional.cross_entropy(lin(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        lin.eval()
        with torch.no_grad():
            tr_acc = (lin(xtr).argmax(1) == ytr).float().mean().item()
            pv = lin(xva).argmax(1).cpu().numpy()
            pt = lin(xte).argmax(1).cpu().numpy()
        rows.append(_row(ep, macro_f1(va_y, pv), macro_f1(te_y, pt), tr_acc))
    return rows


def compute_embeddings(texts, device="cpu", batch_size=128, max_len=MAX_LEN):
    """Dondurulmuş distilbert ile mean-pooled (maske-ağırlıklı) embedding'ler."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
    out = []
    texts = list(texts)
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt").to(device)
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
    return np.concatenate(out)


# ------------------------------------------------------------- finetune
def run_finetune(tr_x, tr_y, va_x, va_y, te_x, te_y, epochs=8, seed=0, batch_size=32,
                 lr=2e-5, device="cuda", fp16=True, num_classes=4):
    """Tüm model eğitilir; erken durdurma yok, her epoch sonunda değerlendirilir."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    use_amp = fp16 and dev.type == "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=num_classes).to(dev)

    def encode(texts):
        enc = tok(list(texts), truncation=True, max_length=MAX_LEN, padding="max_length",
                  return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"]

    tr_ids, tr_mask = encode(tr_x)
    va_ids, va_mask = encode(va_x)
    te_ids, te_mask = encode(te_x)
    ytr = torch.as_tensor(tr_y, dtype=torch.long)

    def predict(ids, mask):
        model.eval()
        preds = []
        with torch.no_grad(), torch.autocast("cuda", enabled=use_amp):
            for i in range(0, len(ids), 256):
                logits = model(input_ids=ids[i:i + 256].to(dev),
                               attention_mask=mask[i:i + 256].to(dev)).logits
                preds.append(logits.argmax(1).cpu())
        return torch.cat(preds).numpy()

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(ytr), generator=gen)
        correct = 0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            with torch.autocast("cuda", enabled=use_amp):
                logits = model(input_ids=tr_ids[idx].to(dev),
                               attention_mask=tr_mask[idx].to(dev)).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), ytr[idx].to(dev))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            correct += (logits.argmax(1).cpu() == ytr[idx]).sum().item()
        rows.append(_row(ep,
                         macro_f1(va_y, predict(va_ids, va_mask)),
                         macro_f1(te_y, predict(te_ids, te_mask)),
                         correct / len(ytr)))  # eğitim sırasında gürültülü etikete doğruluk
    del model, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return rows
