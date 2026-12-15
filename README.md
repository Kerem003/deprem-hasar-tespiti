# Uydu Görüntülerinden Deprem Hasar Tespiti

**Başka afetlerle eğitilen bir Siamese U-Net, 2023 Kahramanmaraş depreminde işe yarıyor mu?**

Derin Öğrenme dersi dönem projesi. Afet öncesi ve sonrası uydu görüntülerinden piksel düzeyinde bina hasar haritası
çıkaran bir Siamese U-Net (ResNet-34) modeli, [xBD](https://xview2.org) veri setinin 10 afetiyle (kasırga, yangın,
sel, tsunami, volkan ve bir deprem) eğitildi ve hiç görmediği **2023 Kahramanmaraş depremi** görüntülerinde
([KATE-CD](https://huggingface.co/datasets/cscrs/kate-cd)) test edildi.

- Rapor (literatür, yöntem, hata analizi, tartışma): [`rapor/Deprem_Hasar_Tespiti_Rapor.docx`](rapor/Deprem_Hasar_Tespiti_Rapor.docx)
- Sunum: [`sunum/Deprem_Hasar_Tespiti_Sunum.pdf`](sunum/Deprem_Hasar_Tespiti_Sunum.pdf)

![Mimari](figures/mimari_siamese_unet.png)

## Sonuçlar

### xBD test seti (933 görüntü, 10 afet)

Skor = 0,3 × lokalizasyon F1 + 0,7 × hasar F1 (xView2 yarışma ölçütü; hasar F1, 4 sınıfın F1'lerinin harmonik ortalaması).

| Model | Skor | Lok. F1 | Hasar F1 | Hasarsız | Az hasarlı | Ağır hasarlı | Yıkılmış |
|---|---|---|---|---|---|---|---|
| Baseline (sadece sonrası) | 0,509 | 0,703 | 0,426 | 0,776 | 0,208 | 0,478 | 0,842 |
| Siamese | 0,713 | 0,823 | 0,667 | 0,917 | 0,423 | 0,726 | 0,853 |
| **Siamese v2** | **0,754** | **0,820** | **0,726** | **0,944** | **0,506** | **0,760** | **0,862** |

Referans: xView2 yarışmasının birincisi ~0,80 (büyük model topluluğu ve çok daha uzun eğitimle).

### KATE-CD / Kahramanmaraş 2023 (38 test görüntüsü, piksel F1, hasarlı sınıf)

**Zero-shot** (hiç Türkiye verisi görmeden; eşik yalnızca KATE-CD doğrulama bölümünde seçildi):

| Model | argmax | Eşik | Eşik + histogram eşleme |
|---|---|---|---|
| Baseline (sadece sonrası) | 0,090 | 0,192 | — |
| Siamese | 0,101 | 0,250 | **0,292** |
| Siamese v2 | 0,091 | 0,140 | 0,214 |

**Az etiketle ince ayar** (KATE-CD eğitim bölümünün bir kısmıyla; 3 tohumun ortalaması ± standart sapma):

| Model · başlangıç | 40 görüntü | 101 görüntü | 404 görüntü |
|---|---|---|---|
| Siamese · xBD ön eğitimli | 0,501 ± 0,046 | 0,526 ± 0,031 | 0,611 ± 0,022 |
| Siamese · sadece ImageNet | 0,469 ± 0,013 | 0,561 ± 0,021 | 0,577 ± 0,018 |
| Sadece sonrası · xBD ön eğitimli | 0,475 ± 0,017 | 0,524 ± 0,080 | 0,555 ± 0,024 |
| Sadece sonrası · sadece ImageNet | 0,488 ± 0,015 | 0,554 ± 0,035 | 0,548 ± 0,013 |

Demodaki model (Siamese v2 + 404 KATE-CD görüntüsüyle ince ayar): F1 0,596, kesinlik 0,720, duyarlılık 0,509, bölge F1 0,686.

**Bulgular**

- xBD'de çok iyi olan model Kahramanmaraş'ta doğrudan işe yaramıyor: en iyi zero-shot F1 0,292. Model hasarı "her yerde" görüyor (argmax ile duyarlılık ~0,7, kesinlik ~0,05). xBD'nin hasar kavramı büyük ölçüde bağlamsal (sel suyu, yanık alan) ve xBD'deki tek deprem (Meksika) neredeyse hiç hasarlı bina içermiyor.
- Öncesi görüntüye histogram eşleme (sensör/mevsim renk farkını giderme) Siamese modellerin yanlış alarmlarını azaltıyor.
- xBD'de daha iyi olan Siamese v2, Türkiye'de Siamese'den kötü: kaynak alandaki başarı hedef alanı garanti etmiyor.
- Sadece 40 etiketli Türkiye görüntüsü F1'i ~0,5'e, 404 görüntü 0,611'e çıkarıyor. Yeterli yerel veriyle Siamese + xBD ön eğitimi en iyi ayar; çok az veride ayarlar arası farklar tohum değişkenliği içinde.

![Az etiketle ince ayar](figures/katecd_ince_ayar.png)

![Zero-shot ve ince ayarlı model](figures/katecd_nitel_karsilastirma.png)

## Repo yapısı

```
├── app/                 Canlı demo (Gradio) ve Kahramanmaraş örnek görüntüleri
├── figures/             Rapor ve README grafikleri
├── models/              Model ağırlıkları (FP16, 20 MB'lık parçalar; kod kendiliğinden birleştirir)
├── notebooks/           Kaggle notebook'ları (xBD veri hazırlama ve eğitim, 01-06)
├── rapor/               Proje raporu (.docx) ve onu üreten betik
├── results/
│   ├── xbd/             xBD eğitim geçmişleri, doğrulama/test sonuçları, karışıklık matrisleri
│   └── katecd/          Kahramanmaraş zero-shot ve ince ayar sonuçları
├── scripts/             KATE-CD deneyleri, grafikler, demo örnekleri
├── sunum/               Proje sunumu (.pptx ve .pdf)
└── src/                 Ortak kod: veri yükleme, model, ölçütler
```

| Dosya | Ne yapar |
|---|---|
| `notebooks/01_veri_kesfi_xbd_deprem_katecd.ipynb` | xBD deprem alt kümesi ve KATE-CD keşfi, sınıf dağılımları |
| `notebooks/02_egitim_verisi_hazirlama.ipynb` | xBD train+test indirme, parça tablosu, katmanlı doğrulama ayrımı, sınıf ağırlıkları |
| `notebooks/03_dataloader_ve_veri_artirma.ipynb` | Dataset, veri artırma, ağırlıklı örnekleyici |
| `notebooks/04_lokalizasyon_unet.ipynb` | Bina lokalizasyon U-Net'i (öncesi görüntü) |
| `notebooks/05_hasar_modelleri_baseline_siamese.ipynb` | Baseline ve Siamese U-Net eğitimi |
| `notebooks/06_siamese_v2_test_ve_katecd.ipynb` | Siamese v2 (focal kayıp), sınıf kalibrasyonu, xBD testi, ilk KATE-CD testi |
| `src/models.py` | `DamageUNet` (Siamese / sadece sonrası), kayıp ve xView2 ölçütü |
| `src/xbd_data.py` | xBD Parquet → JPEG, Dataset, veri artırma |
| `src/agirliklar.py` | Model ağırlıklarını parçalardan yükleme |
| `src/katecd.py` | KATE-CD yükleme, histogram eşleme, tahmin, piksel ve bölge ölçütleri |
| `scripts/katecd_zero_shot.py` | xBD modellerinin Kahramanmaraş'ta zero-shot ölçümü |
| `scripts/katecd_ince_ayar.py` | Az etiketle ince ayar deneyi (%10 / %25 / %100, xBD vs ImageNet başlangıç, 3 tohum) |
| `scripts/katecd_hata_analizi.py` | Hata dökümü: sınır hataları, hiç bulunamayan bölgeler, hasar oranına göre F1 |
| `scripts/grafikleri_uret.py` | KATE-CD grafikleri |
| `app/app.py` | Canlı demo |

## Kurulum

Python 3.10+ ve (önerilen) NVIDIA GPU. CPU'da da çalışır, yalnızca yavaştır.

```bash
git clone https://github.com/Kerem003/deprem-hasar-tespiti.git
cd deprem-hasar-tespiti
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### Model ağırlıkları

Eğitilmiş ağırlıklar repoda hazır gelir, ayrıca indirme gerekmez. GitHub'ın dosya boyutu sınırı nedeniyle yarı
hassasiyetli (FP16) ve parçalara bölünmüş olarak `models/` klasöründe durur; `src/agirliklar.py` parçaları yüklerken
bellekte birleştirir.

| Model | Açıklama |
|---|---|
| `siamese_v2_katecd.pth` | Siamese v2 + KATE-CD eğitim bölümüyle ince ayar (demonun varsayılan modeli) |
| `siamese_v2.pth` | Siamese v2, sadece xBD |
| `siamese.pth` | Siamese (Adım 5), sadece xBD |
| `baseline.pth` | Sadece sonrası görüntü, sadece xBD |

## Canlı demo

```bash
python app/app.py
```

Tarayıcıda `http://127.0.0.1:7860` açılır. Öncesi ve sonrası görüntüyü yükleyin ya da alttaki Kahramanmaraş
örneklerinden birini seçin. Örnek seçildiğinde gerçek etiket (KATE-CD) ve o görüntüdeki F1 de gösterilir.
İnternet bağlantısı gerekmez.

## Deneyleri tekrar üretme

**KATE-CD deneyleri** (yerel GPU; RTX 4050 Laptop ile toplam ~2 saat):

```bash
python scripts/katecd_zero_shot.py        # KATE-CD'yi ilk çalıştırmada indirir (~450 MB) -> results/katecd/zero_shot.csv
python scripts/katecd_ince_ayar.py        # 36 deney -> results/katecd/ince_ayar.csv
python scripts/katecd_ince_ayar.py --kaydet-en-iyi   # demo modeli -> models/siamese_v2_katecd.pth
python scripts/katecd_hata_analizi.py     # results/katecd/hata_analizi*.csv
python scripts/grafikleri_uret.py         # figures/katecd_*.png
python scripts/demo_ornekleri_hazirla.py  # app/ornekler/
python rapor/rapor_olustur.py             # rapor/Deprem_Hasar_Tespiti_Rapor.docx
```

Rapor yeniden üretilirse içindekiler tablosu boş gelir: Word'de açıp tabloya sağ tıklayın → *Alanı Güncelleştir*
(veya Ctrl+A, F9). GPU'daki deterministik olmayan işlemler nedeniyle yeniden eğitimde sonuçlar üçüncü ondalıkta
farklılık gösterebilir.

**xBD eğitimi** Kaggle'da (T4 GPU) yapıldı. `notebooks/` altındaki 01-06 notebook'ları sırayla, her birinin başındaki
"Başlamadan önce" talimatlarına göre çalıştırın (bir notebook'un çıktısı sonrakine Kaggle veri seti olarak eklenir).
Tüm adımlarda `SEED = 42` kullanıldı.

## Veri setleri ve lisanslar

- **xBD**: Gupta vd., 2019. CC BY-NC-SA 4.0. Hugging Face kopyası: `kshitijrajsharma/xview2-xbd`.
- **KATE-CD**: Musaoğlu vd., 2025, *Journal of Applied Remote Sensing* 19(4), 044508. Görüntüler Maxar Open Data
  ve Airbus Pléiades kaynaklı. Veri seti sayfasında açık bir lisans belirtilmiyor; `app/ornekler/` altındaki 5 örnek
  bu veri setinin test bölümünden alındı ve yalnızca demo içindir.

Veriler ve onlardan türetilen modeller yalnızca ticari olmayan, akademik kullanım içindir.
