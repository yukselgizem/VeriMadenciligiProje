# Proje Rehberi — Gürültülü Etiketler, Erken Durdurma ve İnce Ayar (BLG 607)

Bu doküman **sunum ve demoya hazırlanman** için yazıldı: ne yaptığımızı, neden öyle yaptığımızı,
sayıları, sorulabilecek soruları ve araştırman gereken konuları içerir. Sayıların hepsi
`results/` altındaki CSV'lerden gelir; bir sayıdan emin değilsen oradan kontrol et.

İçindekiler
1. Tek sayfada proje
2. Hocanın kurallarına göre eksik kontrolü
3. Teslim ve demo günü adımları
4. Depo haritası ve nasıl çalıştırılır
5. Bilmen gereken kavramlar
6. Tasarım kararları, gerekçeleri ve alternatifleri
7. Tüm sonuçlar
8. Sonuçların yorumu: hipotez ne ölçüde desteklendi?
9. Sınırlılıklar (dürüst liste)
10. Sorulabilecek sorular ve önerilen cevaplar
11. Araştırman gereken konular ve okuma listesi
12. Sunum akışı (15 dk) ve demo senaryosu
13. Doğrulanmamış / dikkat edilecek noktalar

---

## 1. Tek sayfada proje

**Problem.** Gerçek metin etiketleri hatalıdır. Derin ağlar yanlış etiketli örnekleri
ezberleyebilir; bu yüzden eğitimi ne zaman durduracağımız önemlidir.

**Soru (AS).** Etiket gürültüsü arttıkça, tam ince ayarlı transformer ile dondurulmuş temsil +
doğrusal sınıflandırıcının temiz test başarısı ve erken durdurmaya (ED) bağımlılığı nasıl farklılaşır?

**Hipotez.** Simetrik gürültü arttıkça ED'nin temiz test F1 kazancı **G**, ince ayarda
dondurulmuş+doğrusal modele göre daha hızlı artar.
`G = F1_test_temiz(gürültülü val'da en iyi epoch) − F1_test_temiz(son epoch)`.

**Veri.** AG News (4 sınıf). Eğitimden stratified 10k → 8k train / 2k val. Test = resmi test
(7600), asla gürültülenmez. Önce böl, sonra yalnızca train+val'e gürültü ekle.

**Modeller** (hepsi `distilbert-base-uncased`, max_len 128):
`finetune` (tüm model, AdamW 2e-5, batch 32, 8 epoch, ED yok), `frozen_linear` (dondurulmuş gövde,
önbellekli mean-pooled embedding + tek Linear, Adam 1e-3, 8 epoch), `baseline_tfidf`
(TF-IDF + lojistik regresyon).

**Deney.** Gürültü %0/20/40/60 × seed 0,1,2 × 3 strateji = **36 koşu**; her epoch loglanır.
ED, aynı koşunun loglarından post-hoc hesaplanır (ayrı koşu yok).

**Ana sonuç.** G, finetune'da 0,005 → 0,402; frozen'da 0,000 → 0,050 (%0 → %60). Hipotez
**destekleniyor** (3 seed'in 3'ünde aynı yön). ED'siz ince ayar en kırılgan model, ED'li ince
ayar her gürültü düzeyinde en iyi model. Ezberleme doğrudan ölçüldü: %40 gürültüde ince ayar,
yanlış etiketlerin epoch 1'de %5'ini, epoch 8'de %95'ini öğrenmiş.

**Ana sınırlılık.** 3 seed, tek veri kümesi, tek gövde, yalnızca simetrik gürültü; iki modelin
optimizer ayarları farklı ve ayarlanmadı → fark "yalnızca kapasite" diye kesinleştirilemez.

---

## 2. Hocanın kurallarına göre eksik kontrolü

Durum: ✅ tamam · ⚠️ senin yapman gereken / dikkat · ❌ yok (ve neden)

### Sunum ve demo içeriği (hocanın listesi)

| Beklenen içerik | Durum | Nerede |
|---|---|---|
| Araştırma probleminin tanımı ve önemi | ✅ | Slayt 2; rapor Bölüm I |
| Araştırma soruları ve hipotezler | ✅ | Slayt 3; rapor Bölüm I |
| Veri kümeleri, yöntemler, tercih gerekçeleri | ✅ | Slayt 4–5; rapor Bölüm III ("Why We Made These Choices") |
| Deneysel düzenek, karşılaştırmalar, ölçütler | ✅ | Slayt 5–6; rapor Bölüm III |
| Deneysel sonuçlar ve yorum | ✅ | Slayt 7–11; rapor Bölüm V |
| AS'nin ne ölçüde yanıtlandığı, hipotezin desteklenip desteklenmediği | ✅ | Slayt 12; bu doküman §8 |
| Sınırlılıklar ve alternatif yaklaşımlar | ✅ | Slayt 13–14; bu doküman §9, §6 |
| AS/hipotez değiştiyse gerekçe | ✅ değişmedi | Slayt 3'te belirtildi. Tek düzeltme: ara raporda "gürültülü val seçimi ED'yi zayıflatır" tahmini ölçümle yanlışlandı ve raporda düzeltildi (§8) |
| Çalışır demo (temel aşamalar ve işlevler) | ✅ | `python demo.py` (~1 dk, internetsiz, örnek veri) |
| Uzun süren deney için örnek veri | ✅ | `demo_data/` (1200/300/1140). Tam deney sonuçları tablo/grafik olarak hazır |
| Sunum: 15 dk + 5 dk demo/soru, kendi bilgisayarında | ⚠️ | Sunum `presentation/slides.html` (tarayıcı, internetsiz). 14 içerik slaytı ≈ 15 dk. **Kendi bilgisayarında önceden prova et** |
| "Hipotezin desteklenmemesi başarısızlık değil" | — | Bizde destekleniyor; ama §9'daki sınırlılıkları açıkça söylemek daha önemli |

### Proje kodlarının teslimi

| Kural | Durum | Not |
|---|---|---|
| Kaynak kodlar | ✅ | `src/`, `demo.py`, `tests/` |
| Jupyter Notebook | ❌ gerekmiyor | Notebook kullanmadık; her şey komut satırından çalışıyor. "Varsa" denmiş |
| Demo için örnek veri kümeleri | ✅ | `demo_data/*.csv` |
| Yapılandırma dosyaları | ✅ | `requirements.txt`, `README.md` (bayraklar komut satırında) |
| Eğitilmiş modeller | ❌ **kasıtlı** | Finetune ağırlıkları kaydedilmedi (12 model × ~260 MB). Demo modeli ~1 dk'da yeniden eğitiyor; eğitilmiş model "varsa" koşulu. İstersen sorulursa böyle cevapla |
| Önceden hesaplanmış deneysel sonuçlar | ✅ | `results/results.csv`, `summary_*.csv`, `mechanism*.csv`, loglar |
| Sunum dosyası | ✅ | `presentation/slides.html` (+ `figs/`). İstersen PDF'e çevir: tarayıcıda Yazdır → PDF |
| Hepsi ZIP olarak, **ortak son teslim tarihine kadar** | ⚠️ | `python make_submission.py` → `dist/VeriMadenciligi_Proje.zip`. **Son teslim tarihini ben bilmiyorum; sen kontrol et** |
| GitHub bağlantısı (isteğe bağlı) | ⚠️ | Depoda henüz **hiç commit yok**. İstersen commit atıp GitHub'a yüklersin; zorunlu değil |
| Yüklenen orijinal ZIP'in değiştirilmemiş kopyası demoda hazır | ⚠️ | ZIP'i yüklerken bir kopyasını sakla; `dist/` içindeki SHA-256 değerini not et (§3). **Demo, ZIP'ten çıkarılan dosyalarla yapılacak** → demoyu ZIP'ten açılmış klasörde de dene |
| Teslimden sonra yeni deney/geliştirme sayılmaz | ⚠️ | Teslimden sonra kodu/sonuçları değiştirme. Bu yüzden ZIP'i **son halinde** yükle |

### Rapor (ara rapor, ayrı teslim) için hâlâ açık olanlar

| Konu | Durum |
|---|---|
| Yazar/üniversite/e-posta alanları | ⚠️ yer tutucu (`Author One`, `...`) |
| Referans künyelerinin doğrulanması | ⚠️ hafızadan yazıldı, sen kontrol etmelisin (özellikle Zhu vd. 2022, Song vd. 2023) |
| Literatür güncelliği | ⚠️ en yeni kaynak 2023; son 2–3 yıldan 1–2 çalışma ekle (§11) |
| Derleme / sayfa sayısı (6–8) | ⚠️ ben derleyemedim; Overleaf'te kontrol et. Raporu son halinden sonra ZIP'e **PDF olarak** koy |
| Raporun mekanizma bölümü | ⚠️ rapor ezberlemeyi "alt sınırla" anlatıyor; doğrudan ölçüm sonradan yapıldı (slayt 10). İstersen rapora bir paragraf + `mechanism_finetune.pdf` şekli ekle |

---

## 3. Teslim ve demo günü adımları

**Teslimden önce**
1. Raporu Overleaf'te derle, yazar bilgilerini ve referansları düzelt, PDF'i `report/` içine koy (ör. `report/report_tr.pdf`, `report/report_en.pdf`).
2. Sunumdaki "Yazar adları"nı doldur (`presentation/slides.html`, ilk slayt).
3. `python -m pytest -q` (14 test geçmeli).
4. `python make_submission.py` → ekrana ZIP'in **SHA-256**'sı yazılır. Bunu bir yere not et. ZIP içinde ayrıca `MANIFEST.sha256` (her dosyanın özeti) var.
5. ZIP'i sisteme yükle, **aynı dosyanın bir kopyasını** demo bilgisayarına koy. Yüklemeden sonra projede hiçbir şeyi değiştirme.

**Demo günü**
1. ZIP'i yeni bir klasöre çıkar (kendi klasörüne değil). Demo oradan çalışsın.
2. İnternet olmasa da çalışması için: `set HF_HUB_OFFLINE=1` (PowerShell: `$env:HF_HUB_OFFLINE=1`). `distilbert-base-uncased` bu bilgisayarın Hugging Face önbelleğinde olmalı (`~/.cache/huggingface`); **önbelleği temizleme**.
3. `python demo.py` — önceden en az bir kez çalıştır (ilk çalıştırma model yükleme nedeniyle biraz yavaş olabilir).
4. Yedek plan: demo çökerse `results/summary_agg.csv` ve slayt grafiklerini göster.
5. GPU yoksa: `python demo.py --skip_finetune` (yalnızca CPU, hızlı). Anlat: "ince ayarlı kısım GPU gerektirir, sonuçlar önceden hesaplandı."

---

## 4. Depo haritası ve nasıl çalıştırılır

```
src/data.py           AG News yükleme; stratified 10k → 8k/2k; resmi test
src/noise.py          apply_symmetric_noise (tam round(r*n) etiket, diğer 3 sınıftan eşit olasılık)
                      add_noise_to_splits (yalnızca train ve val; farklı alt-seed)
src/models.py         run_tfidf, run_frozen_linear (+compute_embeddings), run_finetune
src/run.py            ana deney; biten (seed,oran,strateji)'yi atlar; --max_samples --epochs
src/analyze.py        post-hoc ED, G, özet tablolar, grafikler
src/mechanism.py      ezberleme + temiz-val ED analizi (ayrı CSV)
src/analyze_mechanism.py   mechanism.csv → tablo ve şekil
src/make_demo_data.py demo_data/ üretir
demo.py               canlı demo
make_submission.py    teslim ZIP'i + SHA-256
tests/                14 test (CPU, sentetik veri)
results/              results.csv (ana), summary_runs/agg.csv, mechanism.csv, mechanism_summary.csv, loglar
report/               report_tr.tex, report_en.tex, figs/
presentation/         slides.html (N: konuşmacı notları, F: tam ekran, ok tuşları)
```

Komutlar: `python -m src.run` (36 koşu, ~35 dk GPU) · `python -m src.analyze` ·
`python -m src.mechanism` (~35 dk) · `python -m src.analyze_mechanism` · `python demo.py`.

CSV şeması (`results.csv`): `seed, noise_type, noise_rate, strategy, epoch, noisy_val_f1, clean_test_f1, noisy_train_acc`.

---

## 5. Bilmen gereken kavramlar

**Etiket gürültüsü türleri.** *Simetrik (tekdüze):* yanlış etiket diğer sınıflardan eşit olasılıkla.
*Asimetrik / sınıfa bağlı:* belirli sınıflar birbirine karışır (Business↔Sci/Tech). *Örneğe bağlı:*
zor/belirsiz örneklerde hata daha olası (en gerçekçisi). Biz yalnızca simetrik kullandık.

**Simetrik gürültünün matematiği.** K=4, oran r: doğru etiket olasılığı 1−r, her yanlış sınıf r/3.
r=0,75'te dört etiket eşit (0,25): etiket gerçekle **ilişkisiz**. r=0,6'da doğru sınıf 0,4,
diğerleri 0,2 → hâlâ en olası tek etiket, o yüzden öğrenme "zor ama mümkün". Bu yüzden %60'ta durduk.

**Ezberleme (memorization).** Modelin genellenebilir örüntü yerine tek tek örneklerin (yanlış)
etiketlerini öğrenmesi. Belirtisi: eğitim doğruluğu yükselirken temiz test başarısı düşer.

**Erken durdurma (ED).** Doğrulama metriği en iyi epoch'ta durmak. Biz her koşuyu 8 epoch
eğitip ED'yi **post-hoc** loglardan seçtik: aynı yörüngenin iki noktasını karşılaştırdığımız için
G'ye ek rastgelelik girmiyor. (Gerçek hayatta eğitim o epoch'ta durdurulurdu; epoch 1..k'nın eğitimi k'den sonrasına bağlı
olmadığı için, tam eğitilmiş yörüngeden o epoch'u okumak durdurulmuş koşuyla aynı modeli verir.)

**G neden "son epoch"a göre?** "ED yapmayan" kullanıcı eğitimi sabit bir bütçeyle bitirir; bizim bütçe
8 epoch. G bu yüzden bütçeye bağlıdır (sınırlılık).

**Tam ince ayar vs. doğrusal prob (linear probing).** İnce ayar: tüm ~66M parametre
güncellenir (kapasite yüksek, ezberlemeye yatkın). Doğrusal prob: gövde sabit; yalnızca
768×4+4 parametre öğrenilir (kapasite düşük). Not: "dondurulmuş+doğrusal" literatürde *linear probing*.

**DistilBERT.** BERT'in bilgi damıtmasıyla küçültülmüş hali (6 katman, ~66M parametre, BERT'in
~%97 başarısını koruyup ~%60 daha hızlı). `uncased` = küçük harfe çevrilir. Seçim nedeni: 36 deneyi
tek 8 GB GPU'da ~35 dk'da koşturmak.

**Mean pooling.** Token vektörlerinin dikkat maskesiyle ağırlıklı ortalaması → cümle vektörü
(768 boyut). Padding token'lar sayılmaz. [CLS] yerine seçildi, çünkü DistilBERT'te ayrı bir cümle
hedefi (NSP) yoktur.

**Makro-F1.** Sınıf başına F1'lerin eşit ağırlıklı ortalaması. AG News dengeli olduğu için
doğruluğa yakın; ama bir sınıf çökerse görünür.

**Stratified bölme.** Sınıf oranlarını koruyan örnekleme/bölme (her sınıftan 2500 → 2000 train + 500 val).

**TF-IDF + LR.** Kelime/ikili frekanslarını ters belge frekansıyla ağırlıklayan seyrek vektör +
lineer sınıflandırıcı. Klasik, ucuz, transformer olmayan referans. Epoch'u yok → G tanımsız.

**AdamW vs Adam.** AdamW ağırlık sönümünü (weight decay) gradyandan ayırır. İnce ayarda standart.
Biz `torch.optim.AdamW` varsayılanını kullandık (weight_decay=0,01), lineer katmanda `Adam` (0).

**fp16 karışık hassasiyet.** İleri/geri geçişin bir kısmı 16 bit; hız ve bellek kazancı;
`GradScaler` küçük gradyanların kaybolmasını önler.

**Seed'ler.** Seed şunları belirler: hangi etiketlerin çevrildiği, modelin başlangıç ağırlıkları
(sınıflandırıcı kafası), veri karıştırma sırası. 10k alt örnek ve train/val bölmesi **sabit**.

**Standart sapma (n=3).** Üç gözlemle hesaplanan std çok kabadır; "anlamlılık testi" olarak
okunmamalı.

---

## 6. Tasarım kararları, gerekçeleri ve alternatifleri

| Karar | Gerekçe | Alternatif / eleştiri |
|---|---|---|
| Önce böl, sonra gürültü | Test temiz kalır; gürültü seçim sürecine sızmaz | — (doğru sıra) |
| Tam `round(r·n)` etiket çevir | Her koşuda gerçek oran = nominal; seed farkı "hangileri"nden gelir | Bağımsız Bernoulli(r) çevirme (oran koşudan koşuya oynar) |
| Simetrik gürültü | En basit kontrollü model; etki ezberlemeye atfedilebilir | Sınıfa/örneğe bağlı gürültü daha gerçekçi (planlı) |
| Gürültü %60'a kadar | K=4'te %75'te etiketler ilişkisiz | %70 deneyebilirdik; bilgi getirmez |
| ED gürültülü val ile | Gürültülü etikete sahip pratisyenin tek sinyali | Temiz val ile ED (ölçtük: fark yok, §7.3) |
| ED post-hoc | Ek rastgelelik yok, tüm yörünge görünür | Gerçek durdurmalı koşu (aynı sonuç) |
| 8 epoch, lr 2e-5, batch 32, zamanlayıcı yok | Standart varsayılan; ezberlemenin görünmesi için yeterince uzun | Isınma + lineer azalan zamanlayıcı; daha az epoch |
| Hiperparametre ayarı yok | Sonuçlar "standart yapılandırma" davranışını anlatır; teste göre ayar yapma riski yok | Ama iki modelin lr/optimizer'ı farklı → adil mi? (§9, §10) |
| frozen için Adam 1e-3 | Lineer katman için yaygın; 8 epoch'ta platoya ulaşıyor | lr taraması yapılmadı |
| Aynı gövde (DistilBERT) | Fark = "ne kadarı değişebilir" | BERT-base/RoBERTa ile tekrar |
| Makro-F1 | Proje tanımı; sınıf hatasını gösterir | Doğruluk (zaten benzer) |
| 10k alt örnek | Hız: 36 koşu ~35 dk | Tam 120k eğitim verisi (çok yavaş) |

---

## 7. Tüm sonuçlar

### 7.1 Ana tablo (3 seed ortalaması; parantez std)

| Gürültü | Model | F1 son | F1 ED | G | ΔF1 (son, %0'a göre) |
|---|---|---|---|---|---|
| %0 | finetune | 0,908 (.008) | 0,913 | 0,005 (.008) | 0,000 |
| | frozen_linear | 0,894 (.001) | 0,894 | 0,000 | 0,000 |
| | tfidf | 0,878 | — | — | 0,000 |
| %20 | finetune | 0,817 (.004) | 0,901 | 0,085 (.001) | 0,091 |
| | frozen_linear | 0,886 (.004) | 0,892 | 0,006 (.004) | 0,008 |
| | tfidf | 0,866 | — | — | 0,012 |
| %40 | finetune | 0,604 (.040) | 0,894 | 0,290 (.040) | 0,304 |
| | frozen_linear | 0,863 (.012) | 0,880 | 0,018 (.010) | 0,032 |
| | tfidf | 0,819 | — | — | 0,059 |
| %60 | finetune | 0,447 (.027) | 0,849 | 0,402 (.042) | 0,461 |
| | frozen_linear | 0,766 (.042) | 0,816 | 0,050 (.036) | 0,128 |
| | tfidf | 0,611 | — | — | 0,267 |

### 7.2 Seed bazında G (tutarlılık)

| Seed | Model | %20 | %40 | %60 | Eğim (10 puan başına) |
|---|---|---|---|---|---|
| 0 | finetune | 0,086 | 0,335 | 0,428 | 0,0761 |
| 0 | frozen | 0,001 | 0,027 | 0,088 | 0,0145 |
| 1 | finetune | 0,083 | 0,275 | 0,354 | 0,0606 |
| 1 | frozen | 0,010 | 0,018 | 0,016 | 0,0027 |
| 2 | finetune | 0,085 | 0,260 | 0,423 | 0,0726 |
| 2 | frozen | 0,007 | 0,007 | 0,045 | 0,0068 |

Her seed'de her gürültü düzeyinde finetune G > frozen G; her finetune eğimi her frozen eğiminden büyük.
**Dikkat:** n=3 ile işaret testinin en küçük tek yönlü p değeri 0,5³=0,125; yani "istatistiksel
olarak anlamlı" demeyiz. Etki büyüklüğü std'ye göre çok büyük, ama bu bir *anlamlılık testi* değil.
Daha çok seed (5–10) bu yüzden planlı.

### 7.3 Mekanizma (ayrı koşu, aynı seed'ler; ana koşuyla temiz test F1'leri birebir aynı çıktı)

Çevrilmiş örneklerde **yanlış etikete uyum ("ezberleme")**, finetune, 3 seed ortalaması:

| Epoch | %20 | %40 | %60 |
|---|---|---|---|
| 1 | 0,055 | 0,049 | 0,074 |
| 2 | 0,085 | 0,090 | 0,119 |
| 4 | 0,246 | 0,352 | 0,568 |
| 6 | 0,590 | 0,798 | 0,907 |
| 8 | **0,892** | **0,953** | **0,985** |

Aynı örneklerde **gerçek etikete doğruluk**: epoch 1'de ~0,88 (%20–40), epoch 8'de 0,05 / 0,01 / 0,007.
Yani model önce çevrilmiş örnekleri *gerçek etikete göre doğru* sınıflıyor, sonra yanlış etikete kayıyor.
frozen_linear'da epoch 8'de ezberleme yalnızca 0,045 / 0,055 / 0,105.
Doğru etiketli örneklerde doğruluk ~0,99'a çıkıyor (modelin öğrenme kapasitesi sorun değil).

**Temiz-val ile ED (üst sınır):**

| Model | Gürültü | G (gürültülü val) | G (temiz val) |
|---|---|---|---|
| finetune | %20 / %40 / %60 | 0,085 / 0,290 / 0,402 | 0,085 / 0,289 / 0,402 |
| frozen | %20 / %40 / %60 | 0,006 / 0,018 / 0,050 | 0,006 / 0,018 / 0,059 |

### 7.4 ED epoch'ları (seed 0,1,2)

finetune: %0 → [6,3,1]; %20 → [2,2,1]; %40 → [1,2,1]; %60 → [1,2,1].
frozen: %0 → [8,7,8]; %20 → [7,7,6]; %40 → [6,2,3]; %60 → [6,3,1].

### 7.5 Ara rapordaki alt sınır ile ölçümün karşılaştırması

Rapor, eğitim doğruluğu `a`'dan şu alt sınırı çıkarmıştı: yanlış etiketlerin en az `(a−(1−r))/r`'si
ezberlenmiştir → %66 / %81 / %90. Doğrudan ölçüm: %89 / %95 / %98,5. Alt sınır doğruydu ve
temkinliydi.

---

## 8. Sonuçların yorumu: hipotez ne ölçüde desteklendi?

- **Hipotez: destekleniyor.** G'nin gürültüye göre eğimi finetune'da ≈0,070, frozen'da ≈0,008
  (10 puan başına); 3/3 seed'de aynı yön. %0'da ikisi ayırt edilemez (G≈0), beklendiği gibi.
- **AS'nin iki yarısı:** (a) *Temiz test başarısı:* ED'siz ince ayar %20'de frozen'ın altına düşer,
  %60'ta TF-IDF'in de altına (0,447 < 0,611); (b) *ED bağımlılığı:* ince ayar ED'ye çok bağımlı
  (G≤0,40), frozen çok az (G≤0,05).
- **Önemli nüans:** ED'li ince ayar her düzeyde en iyi model → frozen'ın "dayanıklılığı" yalnızca
  son epoch'ta kıyaslamanın sonucu. Pratik öneri: gürültülü veride ince ayar yapılacaksa ED şart.
- **Mekanizma:** Fark, ince ayarın yanlış etiketleri ezberlemesiyle uyumlu ve bu doğrudan ölçüldü.
- **Ara rapordaki bir yorum yanlışlandı:** "Gürültülü val ile seçim zayıf olduğu için ED'li F1
  yüksek gürültüde düşüyor" demiştik. Temiz val ile seçince G ve ED'li F1 aynı kalıyor. Yani düşüş
  model seçiminden değil, modelin gürültülü etiketlerden eğitildiği için zaten daha az öğrenmesinden.
  Raporlardaki sınırlılık paragrafı buna göre düzeltildi. (Bu bir "hipotez değişikliği" değil,
  bir yan tahminin düzeltilmesi; hoca sorarsa böyle anlat.)
- **Söylemediğimiz:** farkın yalnızca kapasiteden geldiği (optimizer/öğrenme oranı farkı kontrol
  edilmedi), başka veri/model/gürültü türlerine genellenebildiği, istatistiksel anlamlılık.

---

## 9. Sınırlılıklar (dürüst liste)

1. **3 seed.** Std ve işaret testi çok kaba; anlamlılık iddiası yok.
2. **Alt örnek ve bölme sabit.** Seed'ler yalnızca gürültüyü/başlangıcı değiştirir; farklı alt örneklerin etkisi bilinmiyor.
3. **Tek veri kümesi (4 sınıf, kolay), tek gövde, tek gürültü türü (simetrik).**
4. **Optimizer/öğrenme oranı karıştırıcı faktörü:** finetune AdamW 2e-5 + fp16; frozen Adam 1e-3. Frozen %0'da 5. epoch'ta platoda → yetersiz eğitim olası değil; ama lr taraması yok.
5. **G eğitim bütçesine bağlı** (8 epoch, zamanlayıcı yok, ısınma yok). Daha az epoch/küçük lr ince ayarın "ezberleme penceresini" kaydırır.
6. **Hiperparametreler ayarlanmadı** (bilerek); ince ayar için "en iyi çaba" sonuçlar değil.
7. **Ana tablodaki "train doğruluğu"** finetune'da eğitim sırasında, frozen'da epoch sonunda ölçüldü (karşılaştırılamaz). Mekanizma analizinde ikisi de eval modunda ölçüldü → onu kullan.
8. **Doğrulama da gürültülü** — bu gerçekçi; temiz-val ile fark yok bulduk.
9. **Test seti her epoch'ta loglanıyor ama seçimde kullanılmıyor** (ED yalnızca gürültülü val'e bakar). Test'e göre hiperparametre ayarlanmadı.
10. **Rapor/PDF derlemesi** ve sayfa sayısı bu bilgisayarda doğrulanmadı.

---

## 10. Sorulabilecek sorular ve önerilen cevaplar

### Problem ve motivasyon
**S: Bu problem neden önemli?** Gerçek etiketler (kitle kaynak, kural, zayıf denetim) hatalı; ince
ayar çok yaygın ve ezberlemeye yatkın; ve pratikte durma epoch'u çoğu zaman temiz val olmadan seçiliyor.

**S: Yeni olan ne?** Yeni algoritma yok. Var olan "ED gürültüye karşı yardımcı" bilgisini aynı gövdeli
iki kullanım biçimi için **G ile nicelendirip** gürültü oranının fonksiyonu olarak ölçtük, ve ezberlemeyi
doğrudan gösterdik. Katkı küçük ama savunulabilir; kapsamı abartmıyoruz.

### Hipotez ve tasarım
**S: Neden bu hipotezi kurdunuz?** İnce ayarlı model tüm parametreleri değiştirebildiği için gürültüyü
ezberleyebilir; dondurulmuş modelde yalnızca 3076 parametre var → ezberleyemez → ED'ye ihtiyacı az.

**S: G neden bu şekilde tanımlandı?** ED'nin pratik değerini ölçer: "durma epoch'unu doğru seçmeseydik ne
kaybederdik". Aynı yörüngenin iki noktası → ek rastgelelik yok.

**S: Neden %60'a kadar?** K=4'te %75'te etiketler gerçekle ilişkisiz; %60'ta doğru sınıf hâlâ en olası.

**S: Önce neden böldünüz, sonra gürültü?** Test'in ve bölmenin gürültüden etkilenmemesi için; doğru
sıra bu.

**S: Test seti gürültülenmediyse "ED seçimi" nasıl yapılıyor?** Gürültülü val'in F1'ine göre. Test
yalnızca raporlama için; seçimde kullanılmıyor.

**S: Neden validasyon da gürültülü?** Gerçekçi: pratisyenin elindeki tek etiket gürültülü.
Temiz val'le de denedik: fark yok.

### Yöntem
**S: Neden DistilBERT?** Küçük/hızlı; 36 koşu tek 8 GB GPU'da ~35 dk. Başka gövdeyle tekrar etmek
planlı.

**S: Frozen modelde neden mean pooling?** [CLS] DistilBERT'te ayrı cümle hedefiyle eğitilmedi; mean
pooling standart ve güçlü bir cümle temsili.

**S: Neden farklı öğrenme oranları (2e-5 vs 1e-3)?** Her biri kendi model türü için standart varsayılan
(ince ayarda 1e-3 genelde fazla büyük kabul edilir, lineer katmanda 2e-5 ise yavaş kalırdı; bunu ölçmedik, yaygın uygulamadır). Bu karıştırıcı bir faktör;
sınırlılık olarak söylüyoruz ve lr taraması planlı. Frozen %0 gürültüde 5. epoch'ta platoda.

**S: Neden zamanlayıcı/ısınma yok?** Proje tanımı sabit lr verdi; en basit standart düzenek.
Zamanlayıcı ince ayarın düşüşünü yavaşlatabilir ama ezberlemeyi ortadan kaldırmaz (tahmin; ölçmedik).

**S: fp16 sonuçları etkiler mi?** Aynı makinede aynı seed'lerle yeniden koşunca temiz test F1'leri birebir
aynı çıktı (72 epoch değeri); başka donanımda küçük sapmalar olabilir.

**S: Frozen modelin 8 epoch'u neden anlamlı, tek Linear zaten hızlı yakınsar?** Evet; amaç ince ayarla aynı
epoch eksenini kullanıp G'yi karşılaştırmak. Frozen %0'da 5. epoch'ta platoda.

**S: TF-IDF neden baseline, neden epoch yok?** Transformer olmayan klasik referans. Epoch'u olmadığı
için G tanımsız; ΔF1 raporlanır.

### Sonuçlar
**S: En önemli sonuç nedir?** %60 gürültüde G: finetune 0,402, frozen 0,050; ve ED'li ince ayar (0,849)
hâlâ ED'siz frozen'dan (0,766) ve TF-IDF'ten (0,611) iyi.

**S: İnce ayar neden %0 gürültüde bile G>0 (0,005)?** Temiz veride bile en iyi epoch (ort. 3,3) son
epoch'tan biraz iyi; fark küçük (std 0,008) → pratikte 0.

**S: Frozen için G bazen negatif (demoda −0,004)?** Gürültülü val en iyi epoch'u temiz testte biraz kötü
bir epoch'a götürebiliyor; G negatif olabilir. Ortalamada ≈0.

**S: %60'ta frozen'ın std'si neden büyük?** Etiketlerin %60'ı yanlış; lineer model seed'e göre farklı
bir çözüm buluyor (G 0,016–0,088). Bu yüzden büyüklüğü belirsiz diyoruz.

**S: Sonuçlar istatistiksel olarak anlamlı mı?** n=3 ile anlamlılık testi yapmadık/yapamayız (işaret testi
min p=0,125). Etki büyüklüğü std'ye göre çok büyük ve 3/3 seed'de tutarlı; daha çok seed planlı.

**S: Ezberlediğini nasıl kanıtladınız?** Eğitim kümesinde, çevrilmiş örneklerde yanlış etikete uyumu
epoch'a göre ölçtük: epoch 1'de ~%5 → epoch 8'de %89/95/98,5 (%20/40/60). Aynı örneklerde gerçek etikete
doğruluk 0,88 → 0,01–0,05. Frozen'da en çok %10.

**S: Temiz val kullansaydınız ne olurdu?** G hemen hemen aynı (finetune birebir, frozen en çok +0,010).

**S: Ara rapordaki tahmininiz neden yanlış çıktı?** Ölçmeden yorumlamıştık; ölçünce yanlışladı, düzelttik.

**S: Hangi model "daha dayanıklı"?** Tanıma göre: ED'siz frozen; ED'li ince ayar. Önemli olan hangi
karşılaştırmayı yaptığınız.

### Sınırlılıklar ve alternatifler
**S: Sonuçlar başka veri/gürültü türüne genellenir mi?** Bilmiyoruz; planlı iş: asimetrik gürültü ve
ikinci veri kümesi.

**S: Gerçek gürültü simetrik değil, sonuçlar geçerli mi?** Simetrik gürültü kontrollü bir ilk adım;
asimetrikte (anlamca yakın sınıflar) ezberleme yine olur ama ED'nin seçim sinyali değişebilir (tahmin).

**S: Başka hangi yöntemler denenebilirdi?** Etiket yumuşatma, GCE/simetrik kayıp, Co-teaching,
DivideMix, kayıp-tabanlı örnek ayıklama/cleanlab, LoRA/üst katman ince ayarı, düşük lr + zamanlayıcı,
erken durdurma + ağırlık ortalaması.

**S: Neden bunları denemediniz?** Soru, "ED'nin değeri iki kullanım biçiminde nasıl değişir"di; ED en
basit ve en yaygın savunma olduğu için temel kıyas seçildi. Diğerleri sonraki adım.

**S: İki model neden adil karşılaştırılıyor?** Aynı gövde, veri, gürültü, epoch ekseni ve metrikle.
Ayrılan şey optimizer/lr (varsayılanlar) → sınırlılık.

### Kod/demo
**S: Biten koşuyu nasıl atlıyor?** `results/*.csv`'den (seed, noise_rate, strategy) üçlülerini okur.
Elektrik kesilince gerçekten kullandık.

**S: Testler neyi doğruluyor?** Gerçek gürültü oranı, çevrilen etiketin doğru sınıfta kalmaması ve
diğer sınıflara yaklaşık eşit dağılması, girdinin değişmemesi, seed tekrarlanabilirliği, test'in
dokunulmaması, stratified bölme, post-hoc ED/G (eşitlik dahil), frozen/tfidf modelleri.

**S: Demo neden küçük veriyle?** Tam deney ~35 dk; demo ~1 dk. Sayılar tam deneyden farklı olur ama
yön aynı. Tam sonuçlar tablo/grafikte.

**S: Eğitilmiş model teslim ettiniz mi?** Hayır; ağırlıklar kaydedilmedi (12 × ~260 MB), demo eğitimi
yeniden yapıyor.

---

## 11. Araştırman gereken konular ve okuma listesi

> Aşağıdaki kaynakları **kendin açıp künyesini doğrula**; ben hafızadan yazdım.

**Temel (okumadan sunuma girme)**
- Zhang vd. 2017 — *Understanding deep learning requires rethinking generalization* (ICLR).
- Arpit vd. 2017 — *A closer look at memorization in deep networks* (ICML).
- Song vd. — *Learning from noisy labels with deep neural networks: A survey* (IEEE TNNLS).
- Frénay & Verleysen 2014 — *Classification in the presence of label noise: a survey*.
- Sanh vd. 2019 — *DistilBERT* (arXiv:1910.01108). Devlin vd. 2019 — *BERT*.
- Zhang, Zhao, LeCun 2015 — AG News'in geldiği makale.

**Yakın çalışmalar**
- Li, Soltanolkotabi, Oymak 2020 — *Gradient descent with early stopping is provably robust to label noise* (AISTATS).
- Hendrycks vd. 2019 — *Using pre-training can improve model robustness and uncertainty*.
- Zhu vd. 2022 — *Is BERT robust to label noise?* (Insights Workshop).
- Han vd. 2018 — Co-teaching; Li vd. 2020 — DivideMix.
- Kumar vd. 2022 — *Fine-tuning can distort pretrained features and underperform out-of-distribution* (linear probing vs fine-tuning).
- Northcutt vd. 2021 — *Confident learning* / cleanlab (etiket hatası tespiti).

**Aranması önerilen konular (son 2–3 yıl)**
- "learning with noisy labels" + "large language models / fine-tuning" (LLM çağında etiket gürültüsü).
- "linear probing then fine-tuning (LP-FT)".
- "parameter-efficient fine-tuning noisy labels" (LoRA ve gürültü).
- "early stopping label noise transformers text classification".
- "memorization in language models fine-tuning noisy labels".

**Kendi kendine çalışman gereken teknik konular**
- Cross-entropy, softmax, F1 (precision/recall), makro vs mikro ortalama.
- AdamW, öğrenme oranı zamanlayıcıları (warmup), fp16/GradScaler.
- Transformer/self-attention özeti; DistilBERT damıtma fikri.
- Stratified örnekleme, standart sapma, güven aralığı, bootstrap, eşleştirilmiş test, işaret testi (neden n=3 yetmez).
- TF-IDF ve lojistik regresyon.

---

## 12. Sunum akışı (15 dk) ve demo senaryosu

| Slayt | Konu | Süre |
|---|---|---|
| 1–2 | Başlık, problem ve önem | 2:00 |
| 3 | AS, hipotez, G | 1:00 |
| 4–6 | Veri, yöntemler (gerekçeler), düzenek | 4:00 |
| 7–9 | Sonuçlar: G, tablo, eğriler | 3:30 |
| 10 | Mekanizma (ezberleme) | 1:30 |
| 11 | Temiz-val kontrolü | 1:00 |
| 12–14 | Hipotez değerlendirmesi, sınırlılıklar, alternatifler | 3:00 |
| 15 | Demo | (5 dk demo+soru) |

Toplam ≈ 16 dk; zamana sığmazsa 8 ve 11. slaytı kısalt. `N` tuşu konuşmacı notlarını açar.

**Demo senaryosu (~3 dk):**
1. `python demo.py` başlat. Veri kısmında: sınıf dengesi, "test etiketleri değişti mi: False".
2. Gürültü kısmında: "tam %40.0 oranı, tek örnek: gerçek=3 → gürültülü=0".
3. Beklerken tablo/ED'yi anlat; bitince epoch tablosunda finetune'un düşüşünü ve G'yi göster.
4. Kapanış: "Küçük veri → sayılar farklı, ama G(finetune) > G(frozen)". Tam sonuçlar `results/`.

---

## 13. Doğrulanmamış / dikkat edilecek noktalar

- LaTeX derlemesi, sayfa sayısı ve TikZ şeması bu bilgisayarda doğrulanmadı (derleyici yok).
- Referans künyeleri hafızadan; sen doğrulamalısın.
- Demo bu bilgisayarda (RTX 2080 SUPER, HF önbelleği dolu) çalıştırıldı; başka bilgisayarda ilk çalıştırma
  internet/önbellek gerektirebilir. Demo ZIP'ten çıkarılan klasörde de denenmeli.
- Sunum slaytlarında yazar adları yer tutucu.
- Teslim son tarihi bilgisi bende yok.
- Depoda git commit yok (istersen sen/ben atarız; zorunlu değil).
