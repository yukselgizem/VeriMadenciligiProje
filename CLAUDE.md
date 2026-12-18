Proje: Gürültülü etiketlerin metin sınıflandırmaya etkisi (BLG 607 ara rapor).
RQ: Etiket gürültüsü arttıkça, tam ince ayarlı transformer ile dondurulmuş temsil + doğrusal
sınıflandırıcının temiz test başarısı ve erken durdurmaya bağımlılığı nasıl farklılaşır?
H: Simetrik gürültü oranı arttıkça erken durdurmanın sağladığı temiz test F1 kazancı (G),
ince ayarlı transformerda dondurulmuş+doğrusal modele göre daha hızlı artar.
G = (gürültülü val'da en iyi epoch'taki temiz test F1) - (son epoch'taki temiz test F1).

Veri ve bölme:
- AG News (HF: fancyzhx/ag_news). Eğitimden 10k örnek, bunun 8k'sı train, 2k'sı val. Test = resmi test (7600), asla gürültülenmez.
- Sıra: önce stratified alt örnekleme ve bölme, sonra gürültü (yalnızca train ve val'e). Gürültü seed'e bağlı ve tekrarlanabilir.
- Simetrik gürültü: seçilen oranda örneğin etiketi, doğru sınıf dışındaki sınıflardan birine eşit olasılıkla çevrilir.

Modeller (hepsi aynı gövde: distilbert-base-uncased, max_len 128):
- finetune: tüm model eğitilir. lr 2e-5, batch 32, 8 epoch, AdamW. Erken durdurma YOK; her epoch sonunda değerlendir ve logla.
- frozen_linear: gövde dondurulur, mean-pooled embedding'ler bir kez hesaplanıp önbelleğe alınır; üstüne tek bir torch.nn.Linear, Adam, aynı epoch sayısı, epoch başına logla.
- baseline_tfidf: TF-IDF + LogisticRegression. Sadece son sonuç (epoch yok), ΔF1 raporlanır.
- ES, ayrı koşu değil: aynı koşunun epoch loglarından, gürültülü val F1'i en yüksek epoch seçilerek post-hoc hesaplanır.

Deney: gürültü 0/20/40/60 %, 3 seed (0,1,2), strateji {finetune, frozen_linear, baseline_tfidf}.
Her koşu bir CSV satırı grubu: seed, noise_type, noise_rate, strategy, epoch, noisy_val_f1, clean_test_f1, noisy_train_acc.
Biten koşuyu (seed, noise_rate, strategy) results/*.csv'de kontrol et ve atla; kaldığı yerden devam etsin.
Kodda --max_samples ve --epochs bayrakları olsun (CPU'da hızlı deneme için).
Küçük testler CPU'da (sentetik veriyle), ince ayar Colab GPU'da.
Yapı: src/{data,noise,models,run,analyze}.py, tests/, results/, report/, README.md, requirements.txt