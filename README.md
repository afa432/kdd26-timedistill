# Veri Madenciliği Dönem Projesi: TimeDistill (KDD 2026)

**Makale:** TimeDistill: Efficient Long-Term Time Series Forecasting with MLP via Cross-Architecture Distillation
**ACM DOI:** https://doi.org/10.1145/3770854.3780218 · **arXiv:** https://arxiv.org/abs/2502.15016
**Orijinal kod:** https://github.com/LingFengGold/TimeDistill (commit `08dedd3`, Apache-2.0)

Teslim: rapor 15 Aralık 2026, sunum 21 Aralık 2026.

## Ne yapıyoruz
1. **Tekrar:** iTransformer öğretmeni ile MLP öğrenciyi 4 ETT veri setinde ve 4 ufukta (96, 192, 336, 720) yeniden eğitiyoruz. Girdi uzunluğu 720.
2. **Güvenilirlik kapısı (kendi yöntemimiz):** Öğrencinin çok ölçekli hedefi `(1−ρ)·y + ρ·öğretmen`. ρ her pencere, kanal ve ölçek için ayrı hesaplanıyor: `ρ = sigmoid((e_son − e_öğretmen)/τ)`. Burada `e_son`, "son değeri tekrarla" tahmininin hatası; τ, batch medyanı. Sonuç iki kontrolle karşılaştırılıyor:
   - `fixed`: aynı ortalama ρ, her pencerede sabit;
   - `shuffle`: aynı ρ değerleri, pencereler arasında karıştırılmış.
3. **Az veri:** Öğretmen ve öğrenci, eğitim pencerelerinin en yeni %10, %25, %50 ya da %100'üyle eğitiliyor. Doğrulama ve test bölümleri sabit.
4. **KAN öğrenci (ek deney):** DMLP'nin ilk katmanı (720→d, Linear+ReLU) bir KAN katmanıyla değiştiriliyor. Parametre sayısı denk: KAN ~817 bin, DMLP ~837 bin. Tasarım 2×2: MLP/KAN × damıtma var/yok.

## Klasörler
- `candidates/TimeDistill/`: orijinal kod ve bizim eklerimiz.
  - Mac (MPS/CPU) düzeltmeleri, `TD_DEVICE` ile seçiliyor.
  - `--seed`: upstream'de 2021'e sabitlenmişti, artık seçilebiliyor.
  - `--train_frac`, `--teacher_ckpt`, `--ckpt_tag`.
  - `--kd_mode {orig,gate,fixed,shuffle,label}`.
  - `--results_file`: koşu başına bir JSON satırı, ayrıca pencere bazlı MSE/MAE (`.npz`).
  - `--skip_epoch_test`: her epoch'taki test değerlendirmesini kapatır, varsayılan 1.
  - `models/KANDMLP.py`.
  - NumPy 2 ve Python 3.14 uyumluluk düzeltmeleri.
- `kdd26/grid.py`: deney yöneticisi. Fazlar: `repro` (48 koşu), `main` (360 koşu, 5 tohum), `kan` (48 koşu). Colab koparsa kaldığı yerden devam eder.
- `kdd26/summarize.py`: tabloları üretir. Bizim sonuçları makaledekilerle yan yana koyar; eşleştirilmiş farkları ve %95 güven aralıklarını hesaplar.
- `kdd26/colab_kdd26.ipynb`: **Colab notebook'u.** Bütün çıktılar Drive'a yazılır.
- `candidates/_logs/`: Mac'teki ilk denemelerin logları.
- `patches/`: yedek adaylar için yapılan değişiklikler (ARES).

## Colab
GitHub'da `kdd26/colab_kdd26.ipynb` dosyasını aç, "Open in Colab"a bas ve hücreleri sırayla çalıştır.

## Mac (eski kurulum)
```bash
./setup_mac.sh            # venv kurar, ETTh1 + ETTm1 indirir (uv gerekir)
cd candidates/TimeDistill
TD_DEVICE=mps ./td_run.sh 96
```
Not: `setup_mac.sh`'ın kullandığı `requirements-mac.txt` repoya eklenmemiş.

## İlk sonuç (Mac, ETTh1, girdi 720, ufuk 96, MSE / MAE)
| Model | Makale | Bizim |
|---|---|---|
| iTransformer (öğretmen) | 0.392 / 0.423 (Tablo 17) | 0.392 / 0.423 |
| TimeDistill (iTransformer öğretmeni) | ufuk bazında yok; 4 ufuk ortalaması 0.428 / 0.445 (Tablo 21) | 0.367 / 0.401 |
| DMLP, damıtmasız | ufuk bazında yok; MLP ortalaması 0.502 / 0.489 | 0.416 / 0.437 |

**Dikkat:** Makalenin ufuk bazında verdiği TimeDistill sayıları **ModernTCN öğretmeniyle** elde edilmiş (Tablo 17; örneğin ETTh1-96 için 0.373 / 0.401). iTransformer öğretmeni için makalede yalnızca 4 ufkun ortalaması var (Tablo 21/23). Tekrar tablosunda karşılaştırmayı bu yüzden ortalamalar üzerinden yapıyoruz.

## Repoda olmayanlar
Veri setleri, `.venv`, model checkpoint'leri, yedek adaylar (ARES, SimGCF) ve `notlar/` (yerel çalışma notları) GitHub'a gönderilmez.
