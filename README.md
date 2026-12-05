# Veri Madenciliği Dönem Projesi: TimeDistill (KDD 2026)

**Makale:** TimeDistill: Efficient Long-Term Time Series Forecasting with MLP via Cross-Architecture Distillation
**ACM DOI:** https://doi.org/10.1145/3770854.3780218 · **arXiv:** https://arxiv.org/abs/2502.15016
**Orijinal kod:** https://github.com/LingFengGold/TimeDistill (commit `08dedd3`, Apache-2.0)

Teslim: rapor 15 Aralık 2026, sunum 21 Aralık 2026.

## Klasörler
- `candidates/TimeDistill/`: orijinal kod + Apple Silicon (MPS/CPU) için 4 küçük düzeltme (ikinci commit'te görülebilir; ayrıca `patches/timedistill-mac-mps.patch`).
- `candidates/_logs/`: ilk deneme çalıştırmalarının logları ve scriptleri.
- `patches/`: yedek adaylar için yaptığımız değişiklikler (ARES).

## Başka bir bilgisayarda kurulum
```bash
git clone <bu repo>
cd <repo>
./setup_mac.sh            # venv kurar, ETTh1 + ETTm1 indirir (uv gerekir)
cd candidates/TimeDistill
TD_DEVICE=mps ./td_run.sh 96   # cpu için TD_DEVICE=cpu
```
Tam veri seti (8 veri seti, ~355 MB) orijinal README'deki Google Drive linkinden `dataset/` içine açılır.
Colab/NVIDIA GPU'da `TD_DEVICE` verilmezse varsayılan CUDA kullanılır.

## İlk sonuç (ETTh1, girdi 720, ufuk 96, MSE / MAE)
| Model | Makale | Bizim |
|---|---|---|
| iTransformer (öğretmen) | 0.392 / 0.423 | 0.392 / 0.423 |
| TimeDistill (MLP öğrenci) | 0.373 / 0.401 | 0.367 / 0.401 |
| Düz MLP | – | 0.416 / 0.437 |

## Repoda olmayanlar
Veri setleri, `.venv`, model checkpoint'leri ve yedek adaylar (ARES, SimGCF) GitHub'a gönderilmez.
ARES/SimGCF gerekirse orijinal repolarından klonlanıp `patches/` uygulanır.
