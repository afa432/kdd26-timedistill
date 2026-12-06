# 7 Aralık 2026: durum, kararlar ve bakılacaklar

Bu plan Claude ile Codex (GPT) arasında üç turluk bir tartışmayla çıktı.
- 1. tur: iki model fikirlerini birbirini görmeden üretti. Codex işi üç alt ajana böldü (veri analisti, metodolog/hakem, hikâye).
- 2. tur: Codex, Claude'un önerilerini eleştirdi ve plan kilitlendi.
- 3. tur: Codex, yazılan kodu inceledi.

Ayrıca ayrı bir Claude ajanı literatür taraması yaptı.

## Durum (6 Aralık akşamı)
- 432 run'ın hepsi tamamlandı: repro 48, main 360 ve KAN fazının 36 run'ı.
- 6 Aralık'ta tablo çıkmamasının sebebi bilgisayarın kapanmasıydı. Son özet hücresi hiç çalışmadı. Eğitimlerde bir kayıp yok.
- Özeti yeniden üretmek için ana notebook'taki son hücreyi çalıştırmak yeterli (`summarize.py`). Shard dosyalarını zaten okuyor, elle birleştirmeye gerek yok.

## Ne tuttu, ne tutmadı
- **Gate (eski ana fikir) tutmadı.** 12 hücrenin 12'sinde fixed'den kötü, düşük veride orig'den de kötü. Raporda negatif sonuç olarak kısaca anlatılacak.
- **DMLP'de KD'nin kazancı veri azaldıkça büyüyor.** ETTh1-96'da %100 veride kazanç 0.042, %10 veride 0.188.
- **KAN öğrenci KD'siz bile KD almış DMLP kadar iyi** (ETTh1-96: 0.371'e karşı 0.373).
  - KD, ETTh1'de KAN'ı kötüleştiriyor: −0.010 ve −0.025, CI sıfırı dışarıda bırakıyor.
  - ETTm1'de KD'nin KAN'a etkisi yaklaşık 0.
  - Literatürde forecasting için KAN öğrenciye distillation yapan bir çalışma bulunamadı, bu sonuç yeni görünüyor.
- **Betimleyici gözlem:** KD'nin kazancı, öğretmenin öğrenciden ne kadar iyi olduğuyla birlikte artıyor.
  - Seed'ler aynıyken korelasyon 0.875, seed'ler ayrılınca 0.75.
  - Codex'in uyarısı: iki eksende de aynı nokd baseline'ı var. Bu yüzden bu gözlem yalnızca ekte, betimleyici olarak gösterilecek, ana iddia yapılmayacak.

## Notebook'lar (sırayla Run all)
Hepsi Drive'a yazıyor. Colab koparsa yeniden Run all yapılır ve kaldığı yerden devam eder. Hiçbir notebook yeni öğretmen eğitmiyor, mevcut checkpoint'leri kullanıyor.

| # | Notebook | Run sayısı | Süre (T4, 3 paralel) | Cevapladığı soru |
|---|---|---|---|---|
| 1 | [N1_teacher_attribution](https://colab.research.google.com/github/afa432/kdd26-timedistill/blob/main/kdd26/notebooks/N1_teacher_attribution.ipynb) | 32 | 2–4 sa | KD'nin kazancı öğretmenin bilgisinden mi geliyor, yoksa ek loss teriminden mi? (`label_only` ve `perm_teacher` kontrolleri) |
| 2 | [N2_kan_fairness](https://colab.research.google.com/github/afa432/kdd26-timedistill/blob/main/kdd26/notebooks/N2_kan_fairness.ipynb) | 32–36 | 1.5–3 sa | KAN için α/β validation'a göre ayarlanınca KD hâlâ zarar veriyor mu? |
| 3 | [N3_kan_scarcity](https://colab.research.google.com/github/afa432/kdd26-timedistill/blob/main/kdd26/notebooks/N3_kan_scarcity.ipynb) | 20–30 | 1–2 sa | %25 veride KD, KAN'a yardım ediyor mu? (N2 bitmiş olmalı) |
| 4 | [N4_matched_budget](https://colab.research.google.com/github/afa432/kdd26-timedistill/blob/main/kdd26/notebooks/N4_matched_budget.ipynb) | 6 | 0.5–1.5 sa | Kazanç yalnızca daha uzun eğitimden mi geliyor? (sabit 20 epoch) |
| 5 | [N5_teacher_ladder](https://colab.research.google.com/github/afa432/kdd26-timedistill/blob/main/kdd26/notebooks/N5_teacher_ladder.ipynb) | 36 | 2–3 sa | Öğretmen zayıflatılıp öğrenci sabit tutulunca kazanç nasıl değişiyor? |

N1, N4 ve N5 birbirinden bağımsız, ayrı sekmelerde aynı anda çalışabilir (Colab Pro). N3 ise N2 bittikten sonra çalıştırılmalı.

N1'in karar kuralı (önceden belirlendi): %25 veride `orig`, iki kontrolü de ≥%1 farkla ve CI > 0 olacak şekilde, iki veri setinde de geçerse "öğretmenin hizalanmış sinyali önemli" denebilir. Geçmezse kontrollerin kazancın ne kadarını tekrar ürettiği raporlanır.

## Bakılacaklar
- [ ] **Shuffle modunun anlamı:** `shuffle` öğretmenin tahminlerini değil, gate'in ρ ağırlıklarını pencereler arasında karıştırıyor. Raporda öyle yazılmalı. Öğretmen sinyalini karıştıran kontrol artık `perm_teacher` (N1).
- [ ] **KAN α/β adaleti:** ETTh1 için kullanılan α=β=2 DMLP için ayarlanmıştı. N2 bunun sonucunu verecek.
- [ ] **KAN ETTh1 run'ları yaklaşık 6 epoch'ta erken duruyor.** Validation eğrilerine bakılmalı (`logs/*KANDMLP*.log`).
- [ ] **Parametre sayıları:** KAN, H96'da %2.3 daha az, H336'da %22 daha az parametreye sahip. Raporda belirtilmeli. Feature genişliği 56'ya karşı 512 olduğu için feature-KD'nin FFT boyutu da farklı.
- [ ] **ETTh2 reprodüksiyon farkı:** TimeDistill ortalama MSE'si bizde 0.369, makalede 0.345. Raporda açıkça yazılmalı.
- [ ] **Fark analizi (gap law):** yalnızca ekte, çapraz-seed duyarlılığıyla birlikte gösterilmeli.
- [ ] **Literatür:** [M] işaretli kaynaklar (Cho & Hariharan 2019, TAKD, Stanton 2021, Tf-KD) atıf yapmadan önce kontrol edilmeli.
- [ ] **CI'lar:** sabit kronolojik split'e koşullu ve noktasal. Üç seed sınırlı bir kanıt, raporda bu belirtilmeli.
- [ ] **AMP kapalı kalmalı.** AMP dalı KD'yi atlıyor.
- [ ] **Tarihler:** rapor 15 Aralık 24:00, sunum 21 Aralık. Notebook sonuçları en geç 12 Aralık'ta hazır olmalı.

## Bildiri hikâyesi (taslak)
"TimeDistill, test edilen ETT split'lerinde DMLP'yi tutarlı biçimde iyileştiriyor ve kazanç veri azaldıkça büyüyor. Benzer büyüklükte bir KAN öğrenci aynı amaç fonksiyonuna farklı tepki veriyor: KD'siz haliyle KD almış DMLP'ye yetişiyor ve ETTh1'de KD onu kötüleştiriyor. Güvenilirlik gate'i basit sabit karışımı geçemiyor. Bu nedenle çalışma, orijinal amaç fonksiyonunun ne zaman işe yaradığına ve kazancın ne kadarının hizalanmış öğretmen hedeflerine bağlı olduğuna odaklanıyor."

N1–N3'ün sonucuna göre kesinleşecek.
