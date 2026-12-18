# Gürültülü Etiketlerin Metin Sınıflandırmaya Etkisi (BLG 607)

**Araştırma sorusu.** Etiket gürültüsü arttıkça, tam ince ayarlı transformer ile dondurulmuş
temsil + doğrusal sınıflandırıcının temiz test başarısı ve erken durdurmaya (ED) bağımlılığı
nasıl farklılaşır?

**Hipotez.** Simetrik gürültü oranı arttıkça ED'nin sağladığı temiz test F1 kazancı
`G = F1_test(en iyi gürültülü-val epoch'u) − F1_test(son epoch)` ince ayarda dondurulmuş+doğrusal
modele göre daha hızlı artar. **Sonuç: destekleniyor** (3 seed'in 3'ünde; `report/` ve `results/`).

## Klasör yapısı

| Yol | İçerik |
|---|---|
| `src/data.py` | AG News yükleme, stratified 10k → 8k train / 2k val, resmi test (7600) |
| `src/noise.py` | Simetrik gürültü (yalnızca train/val; test dokunulmaz, seed'e bağlı) |
| `src/models.py` | `finetune`, `frozen_linear`, `baseline_tfidf` |
| `src/run.py` | Ana deney koşucusu (biten koşuyu atlar, kaldığı yerden devam eder) |
| `src/analyze.py` | Post-hoc ED, `G`, özet tablolar, grafikler |
| `src/mechanism.py` | Ezberleme ve temiz-val ED üst sınırı analizi |
| `demo.py`, `demo_data/` | ~1 dakikalık canlı demo (internetsiz, örnek veriyle) |
| `tests/` | Birim testleri (CPU, sentetik veri) |
| `results/` | Tüm epoch logları ve özetler (önceden hesaplanmış sonuçlar) |
| `report/` | IEEE formatlı ara rapor (TR/EN, LaTeX) ve şekiller |
| `presentation/` | Sunum (`slides.html`, tarayıcıda açılır) |

## Kurulum

```bash
pip install -r requirements.txt
# GPU için CUDA'lı torch: pip install torch --index-url https://download.pytorch.org/whl/cu128
```
İlk çalıştırmada `distilbert-base-uncased` ve (tam deney için) `fancyzhx/ag_news` Hugging Face'ten
indirilir ve yerel önbelleğe alınır. **Demo, bu önbellek varsa tamamen internetsiz çalışır**
(`HF_HUB_OFFLINE=1`).

## Demo (≈1 dk, GPU'da; `--skip_finetune` ile yalnızca CPU)

```bash
python demo.py                      # %40 gürültü, 6 epoch
python demo.py --noise_rate 0.6
python demo.py --skip_finetune      # CPU'da hızlı gösterim
```
Çıktı: gürültü doğrulaması (gerçek oran, test dokunulmamış), epoch tablosu, post-hoc ED ve `G`.
`demo_out/` altına CSV ve grafik yazar.

## Testler

```bash
python -m pytest -q          # 14 test, CPU, sentetik veri
```

## Tam deneyi yeniden üretme

```bash
python -m src.run                    # 4 oran x 3 seed x 3 strateji = 36 koşu -> results/results.csv
python -m src.analyze                # results/summary_*.csv + report/figs/*
python -m src.mechanism              # results/mechanism.csv (ezberleme analizi)
python -m src.run --max_samples 600 --epochs 2 --out_dir results_smoke   # hızlı deneme
```
RTX 2080 SUPER'da bir ince ayar koşusu ≈163 sn, tüm deney ≈35 dk. `src/run.py` biten
`(seed, noise_rate, strategy)` üçlüsünü `results/*.csv`'de bulup atlar; yarıda kesilirse aynı
komutla devam edilir. Aynı makinede aynı seed'lerle yeniden koşum temiz test F1'lerini birebir
yeniden üretti (72 epoch değerinde fark 0,0); farklı GPU/kütüphane sürümünde son basamaklarda
küçük farklar olabilir.

## Bilinen sınırlılıklar

Tek veri kümesi (AG News), tek gövde (DistilBERT), yalnızca simetrik gürültü, 3 seed, ayarlanmamış
hiperparametreler; finetune (AdamW 2e-5, fp16) ve frozen_linear (Adam 1e-3) farklı optimizer
ayarları kullanır. Ayrıntı: `report/` ve `DETAYLI_REHBER.md`.
