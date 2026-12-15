"""Proje raporunu (rapor/Deprem_Hasar_Tespiti_Rapor.docx) sonuç dosyalarından üretir.

Tablolardaki ve metindeki sayılar results/ altındaki CSV dosyalarından okunur; deneyler yeniden çalıştırılırsa
bu betik tekrar çalıştırılarak rapor güncellenebilir.

Kullanım: python rapor/rapor_olustur.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from docx_yardimci import Rapor  # noqa: E402

RX = os.path.join(ROOT, "results", "xbd")
RK = os.path.join(ROOT, "results", "katecd")
FIG = os.path.join(ROOT, "figures")
OUT = os.path.join(HERE, "Deprem_Hasar_Tespiti_Rapor.docx")

EKIP = [("Kerem Taşpınar", "24120205063", "Model mimarisi, eğitim ve ince ayar"),
        ("Ahmet Kargı", "24120205078", "Veri setleri, ön işleme ve literatür"),
        ("Muhammed Akif Yıldız", "24120205086", "Değerlendirme, hata analizi ve demo")]
DERS = "Derin Öğrenme"
TARIH = "Aralık 2026"


def f(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def pct(x, n=1):
    return f"%{100 * x:.{n}f}".replace(".", ",")


BIRLER = {"1": "bir", "2": "iki", "3": "üç", "4": "dört", "5": "beş", "6": "altı", "7": "yedi", "8": "sekiz", "9": "dokuz"}
ONLAR = {"1": "on", "2": "yirmi", "3": "otuz", "4": "kırk", "5": "elli", "6": "altmış", "7": "yetmiş", "8": "seksen",
         "9": "doksan"}


def _son_kelime(s):
    """Sayının Türkçe okunuşundaki son kelime ("0,667" → "yedi", "%10" → "on", "2.000" → "bin")."""
    s = s.strip().lstrip("%")
    grup = s.split(",")[-1] if "," in s else s.replace(".", "")
    d = "".join(c for c in grup if c.isdigit())[::-1]
    if d and d[0] != "0":
        return BIRLER[d[0]]
    if len(d) > 1 and d[1] != "0":
        return ONLAR[d[1]]
    if len(d) > 2 and d[2] != "0":
        return "yüz"
    if "," not in s and len(d) > 3 and int(d) > 0:
        return "bin"
    return "sıfır"


def ek(s, tur):
    """Sayıya ünlü/ünsüz uyumuna uygun ek ekler: ek("0,667", "e") → "0,667'ye". tur: e, de, den, dir, i, si, sinin, sinde."""
    w = _son_kelime(s)
    v = [c for c in w if c in "aeıioöuü"][-1]
    a2 = "a" if v in "aıou" else "e"
    a4 = {"a": "ı", "ı": "ı", "o": "u", "u": "u", "e": "i", "i": "i", "ö": "ü", "ü": "ü"}[v]
    sesli = w[-1] in "aeıioöuü"
    d = "t" if w[-1] in "fstkçşhp" else "d"
    return s + "'" + {"e": ("y" if sesli else "") + a2, "de": d + a2, "den": d + a2 + "n", "dir": d + a4 + "r",
                      "i": ("y" if sesli else "") + a4, "si": ("s" if sesli else "") + a4,
                      "sinin": ("s" if sesli else "") + a4 + "n" + a4 + "n",
                      "sinde": ("s" if sesli else "") + a4 + "nd" + a2}[tur]


# ----------------------------------------------------------------------------------- veriler
test = pd.read_csv(os.path.join(RX, "test_sonuclari.csv"))
val2 = pd.read_csv(os.path.join(RX, "karsilastirma_val_v2.csv"))
by_dis = pd.read_csv(os.path.join(RX, "test_afet_bazinda.csv"))
loc_hist = pd.read_csv(os.path.join(RX, "loc_history.csv"))
cw = json.load(open(os.path.join(RX, "class_weights.json"), encoding="utf8"))
bias = json.load(open(os.path.join(RX, "sinif_kaydirma.json"), encoding="utf8"))
cm4 = pd.read_csv(os.path.join(RX, "test_karisiklik_hasar.csv"), index_col=0)
eq = pd.read_csv(os.path.join(RX, "xbd_deprem_sinif_dagilimi.csv"))
kate_dist = pd.read_csv(os.path.join(RK, "katecd_sinif_dagilimi.csv"))
zs = pd.read_csv(os.path.join(RK, "zero_shot.csv"))
fs_path = os.path.join(RK, "ince_ayar.csv")
fs = pd.read_csv(fs_path) if os.path.exists(fs_path) else None
demo_path = os.path.join(RK, "demo_modeli.csv")
demo = pd.read_csv(demo_path).iloc[0] if os.path.exists(demo_path) else None

T = test[test["tahmin"] == "kalibre"].set_index("model")
t_base, t_siam, t_v2 = T.loc["baseline"], T.loc["siamese"], T.loc["siamese_v2"]
t_v2_raw = test[(test["model"] == "siamese_v2") & (test["tahmin"] == "ham")].iloc[0]
best_loc = loc_hist.loc[loc_hist["f1"].idxmax()]
zs_best = zs.loc[zs["f1"].idxmax()]
zs_v2_arg = zs[(zs["model"] == "siamese_v2") & (zs["ayar"].str.startswith("argmax"))].iloc[0]
zs_v2_thr = zs[(zs["model"] == "siamese_v2") & (zs["ayar"] == "eşik")].iloc[0]
zs_v2_hist = zs[(zs["model"] == "siamese_v2") & (zs["ayar"] == "eşik + hist")].iloc[0]
zs_s1_thr = zs[(zs["model"] == "siamese") & (zs["ayar"] == "eşik")].iloc[0]
zs_s1_hist = zs[(zs["model"] == "siamese") & (zs["ayar"] == "eşik + hist")].iloc[0]
zs_base_thr = zs[(zs["model"] == "baseline") & (zs["ayar"] == "eşik")].iloc[0]

R = Rapor()

# ----------------------------------------------------------------------------------- kapak
for _ in range(5):
    R.p("")
R.p((f"{DERS} Dersi Dönem Projesi Raporu", "b"), align="center", size=13, after=24)
R.p(("Uydu Görüntülerinden Deprem Hasar Tespiti:", "b"), align="center", size=20, after=2)
R.p(("Başka Afetlerle Eğitilen Siamese U-Net Modelinin 2023 Kahramanmaraş Depremine Aktarımı", "b"),
    align="center", size=15, after=36)
R.p(("Hazırlayanlar", "b"), align="center", size=12, after=6)
for ad, no, gorev in EKIP:
    R.p((ad, "b"), f" · {no}", align="center", size=12, after=0)
    R.p((gorev, "i"), align="center", size=10.5, after=8)
R.p("")
R.p(TARIH, align="center", size=12, after=2)
R.page_break()

# ----------------------------------------------------------------------------------- özet
R.h1("Özet")
R.p("Bu projede, afet öncesi ve sonrası çekilmiş çok yüksek çözünürlüklü uydu görüntülerinden bina düzeyinde hasar "
    "tespiti yapan bir derin öğrenme modeli geliştirilmiş ve modelin hiç görmediği bir ülkeye ve afet türüne ne kadar "
    "genelleştiği incelenmiştir. Model, ortak ağırlıklı ResNet-34 kodlayıcı ve U-Net kod çözücüden oluşan bir Siamese "
    "değişim tespiti ağıdır ve xBD veri setinin on afetinden (kasırga, yangın, sel, tsunami, volkan ve bir deprem) "
    "toplam 2.519 eğitim görüntüsüyle eğitilmiştir. xBD test setinde, xView2 yarışma ölçütüne göre "
    f"{f(t_v2['score'])} skor (bina lokalizasyonu F1 {f(t_v2['loc_f1'])}, dört sınıflı hasar F1 {f(t_v2['dmg_f1'])}) "
    f"elde edilmiş; yalnızca afet sonrası görüntüyü kullanan aynı mimarideki temel modele ({f(t_base['score'])}) göre "
    "belirgin bir üstünlük sağlanmıştır.")
fs_sum = ""
if fs is not None and len(fs):
    g = fs.groupby(["model", "baslangic", "oran"])["f1"].mean()
    full = g.get(("siamese", "xbd", 1.0), np.nan)
    small = g.get(("siamese", "xbd", 0.1), np.nan)
    fs_sum = (f" KATE-CD eğitim bölümünden yalnızca 40 görüntüyle (%10) yapılan ince ayar piksel F1 değerini {f(small)} "
              f"düzeyine, 404 görüntünün tamamıyla yapılan ince ayar ise {f(full)} düzeyine çıkarmıştır. Hata analizi, "
              "zero-shot yanlış alarmlarının büyük çoğunluğunun gerçek hasardan uzakta oluştuğunu, ince ayar sonrası "
              "kalan hataların ise ağırlıkla küçük ve dağınık hasarlarda toplandığını göstermiştir.")
R.p("Modelin Türkiye'ye aktarımı, 2023 Kahramanmaraş depremine ait etiketli KATE-CD veri setiyle ölçülmüştür. "
    "Türkiye verisi görmeden (zero-shot) yapılan tahminlerde model hasarlı bölgelerin önemli bir kısmını bulmasına "
    f"rağmen çok fazla yanlış alarm üretmiş, piksel F1 en iyi ayarda {f(zs_best['f1'])} ile sınırlı kalmıştır. "
    "Öncesi görüntünün renk dağılımını sonrasına eşleyen basit bir radyometrik normalizasyonun Siamese modelin "
    "yanlış alarmlarını azalttığı gösterilmiştir." + fs_sum + " Sonuçlar, başka afetlerden öğrenilen hasar "
    "bilgisinin Türkiye'deki deprem hasarına doğrudan aktarılamadığını, ancak az sayıda yerel etiketle hızla "
    "uyarlanabildiğini göstermektedir. Eğitilen model, yerel olarak çalışan bir Gradio arayüzüyle canlı demo "
    "hâline getirilmiştir.")
R.p(("Anahtar kelimeler: ", "b"), "deprem hasar tespiti, değişim tespiti, Siamese ağ, U-Net, xBD, KATE-CD, alan kayması, "
    "transfer öğrenme")
R.page_break()

R.h1("İçindekiler")
R.toc()
R.page_break()

# ----------------------------------------------------------------------------------- 1 giriş
R.h1("1. Giriş")
R.h2("1.1. Problem tanımı")
R.p("6 Şubat 2023'te Kahramanmaraş merkezli iki büyük deprem on bir ili etkilemiş, on binlerce binanın yıkılmasına ya "
    "da ağır hasar görmesine yol açmıştır. Böyle bir afetin ilk saatlerinde arama-kurtarma ekiplerinin ve afet "
    "yönetiminin en çok ihtiyaç duyduğu bilgi, hangi bölgelerde ve hangi binalarda hasar olduğudur. Sahadan bu bilgiyi "
    "toplamak günler sürebilir; çok yüksek çözünürlüklü (0,3–0,5 m) uydu görüntüleri ise geniş alanları birkaç saat "
    "içinde kapsayabilir. Ancak binlerce kilometrekarelik görüntünün uzmanlarca elle incelenmesi de yavaştır. Bu "
    "nedenle afet öncesi ve sonrası görüntüleri karşılaştırıp hasarı otomatik olarak haritalayan modeller hem "
    "araştırmada hem de uygulamada (ör. Copernicus EMS, Microsoft AI for Good, Maxar) önemli bir yer tutmaktadır.")
R.p("Bu projede çözülen problem şudur: Aynı bölgenin afet öncesi ve sonrası uydu görüntüleri verildiğinde, her pikselin "
    "bina olup olmadığını ve bina ise hasar derecesini (hasarsız, az hasarlı, ağır hasarlı, yıkılmış) tahmin etmek. "
    "Bu bir ", ("çok sınıflı anlamsal bölütleme", "i"), " ve aynı zamanda bir ", ("değişim tespiti", "i"), " problemidir.")
R.h2("1.2. Araştırma sorusu ve projenin özgün yönü")
R.p("Bina hasar tespiti için en büyük açık veri seti olan xBD, ağırlıklı olarak ABD'deki kasırga, yangın ve sel "
    "afetlerinden oluşur; deprem olarak yalnızca 2017 Meksika depremini içerir ve bu depremde hasarlı bina sayısı çok "
    "azdır. Türkiye'deki deprem hasarı ise farklı bir görünüme sahiptir: yoğun kent dokusunda çok katlı betonarme "
    "binalar, katların üst üste çöktüğü (pancake) yıkılmalar ve enkaz yığınları. Bu nedenle projenin araştırma sorusu:")
R.p(("“Başka ülkelerin ve başka afet türlerinin verisiyle eğitilen bir hasar tespit modeli, 2023 Kahramanmaraş "
     "depreminde ne kadar başarılı olur; başarısızsa neden, ve bu açık az sayıda yerel etiketle ne ölçüde kapatılabilir?”", "i"),
    align="center")
R.p("Projenin hedeflediği çıktılar: (i) xBD üzerinde eğitilmiş ve test edilmiş bir Siamese U-Net hasar modeli, "
    "(ii) bu modelin Kahramanmaraş görüntülerinde hiç ek eğitim olmadan (zero-shot) ölçülmesi ve hata analizi, "
    "(iii) az sayıda Türkiye etiketiyle ince ayar deneyleri ve (iv) öncesi/sonrası görüntü yüklenerek hasar haritası "
    "üreten canlı bir demo.")

# ----------------------------------------------------------------------------------- 2 literatür
R.h1("2. İlgili Çalışmalar")
R.h2("2.1. Klasik yaklaşımlar")
R.p("Uzaktan algılamada hasar tespiti uzun süre klasik değişim tespiti yöntemleriyle yapılmıştır: görüntü farkı ya da "
    "oranı, değişim vektörü analizi, temel bileşen analizi ile k-ortalamalar kümelemesi [11] ve doku (GLCM) ya da "
    "nesne tabanlı özniteliklerle eğitilen destek vektör makineleri veya rastgele ormanlar. Dong ve Shan [10], "
    "deprem kaynaklı bina hasarı tespiti için optik, SAR ve LiDAR tabanlı yöntemleri kapsamlı biçimde derlemiştir. Bu "
    "yöntemlerin güçlü yanı az veriyle çalışabilmeleri ve yorumlanabilir olmalarıdır; zayıf yanı ise el ile "
    "tasarlanmış özniteliklerin farklı sensör, aydınlatma, mevsim ve bakış açısına karşı kırılgan olması ve hasar "
    "derecesini (az/ağır/yıkılmış) ayırt etmekte yetersiz kalmasıdır.")
R.h2("2.2. Derin öğrenme yaklaşımları ve xView2")
R.p("Gupta vd. [1] tarafından yayımlanan xBD veri seti ve onunla düzenlenen xView2 yarışması (2019), alanı derin "
    "öğrenmeye taşımıştır. Yarışmanın birincisi olan çözüm [9], öncesi görüntüden bina lokalizasyonu ve öncesi+sonrası "
    "görüntülerden hasar sınıflandırması yapan iki aşamalı, birden çok büyük kodlayıcıdan (ResNet, SE-ResNeXt, DPN, "
    "SENet) oluşan bir Siamese U-Net topluluğu kullanmıştır. Weber ve Kané [8], öncesi ve sonrası özelliklerin "
    "ağın içinde birleştirildiği (multi-temporal fusion) Mask R-CNN tabanlı bir yaklaşım önermiştir. Değişim "
    "tespitinde ortak ağırlıklı (Siamese) tam evrişimli ağlar Daudt vd. [4] tarafından yaygınlaştırılmıştır.")
R.p("Sonraki çalışmalar mimariyi geliştirmiştir: ChangeOS [6] lokalizasyon ve hasar sınıflandırmasını nesne "
    "tabanlı bir değişim tespiti çerçevesinde birleştirmiş, BDANet [7] iki aşamalı yapıya çapraz yönlü dikkat "
    "modülleri eklemiştir. Daha yakın tarihli SAM-CD [15] gibi yöntemler, büyük temel modellerin (Segment Anything) "
    "kodlayıcılarını değişim tespitine uyarlamaktadır.")
R.h2("2.3. 2023 Kahramanmaraş depremi üzerine çalışmalar")
R.p("Xia vd. [12], xBD ile eğitilmiş BDANet modelini 2023 depreminde İslahiye bölgesine ek eğitim yapmadan "
    "uygulamış ve bölgedeki hasar örneklerinin eğitim için yetersiz olduğunu belirtmiştir. Wang vd. [13], xView2 ile ön "
    "eğitimli bir modeli yarı denetimli ince ayarla on iki yeni afete aktarmış ve xBD'deki deprem kaynaklı hasar "
    "örneklerinin azlığı nedeniyle önceden eğitilmiş modelin Türkiye depremindeki hasarın çoğunu tanıyamadığını "
    "raporlamıştır. Musaoğlu vd. [14] ise Maxar ve Airbus Pléiades görüntülerinden oluşan, yedi ili kapsayan ve hasarlı "
    "binaların poligonlarla etiketlendiği KATE-CD veri setini yayımlamış, SAM-CD çerçevesiyle referans sonuçlar "
    "vermiştir. Bu projede Türkiye testi için KATE-CD kullanılmıştır. Çok modlu (optik + SAR) BRIGHT veri seti [16] de "
    "aynı depremi içeren güncel bir kaynaktır.")
R.table(
    ["Yaklaşım", "Örnek", "Güçlü yönler", "Zayıf yönler"],
    [["Klasik değişim tespiti", "Görüntü farkı, PCA + k-ortalamalar [11]", "Etiket gerektirmez, hızlı, yorumlanabilir",
      "Renk/mevsim/bakış açısı farkına duyarlı, hasar derecesi veremez"],
     ["Elle öznitelik + makine öğrenmesi", "GLCM doku + SVM / rastgele orman [10]", "Az etiketle çalışır",
      "Öznitelikler sahneye özgü, genelleşmesi zayıf"],
     ["Tek görüntülü CNN", "Sadece sonrası görüntüde U-Net", "Öncesi görüntü gerekmez",
      "Hasarı sağlam ama farklı görünen binadan ayırmakta zorlanır"],
     ["Siamese CNN (değişim tespiti)", "xView2 birincisi [9], FC-Siam [4], bu proje", "Değişimi doğrudan modeller, xBD'de en iyi sonuçlar",
      "Öncesi/sonrası hizalama ve radyometrik farka duyarlı"],
     ["Nesne tabanlı / dikkatli modeller", "ChangeOS [6], BDANet [7]", "Bina düzeyinde tutarlı karar, daha yüksek doğruluk",
      "Daha karmaşık, daha çok hesaplama"],
     ["Temel model uyarlaması", "SAM-CD [15], KATE-CD referansı [14]", "Güçlü genel görsel temsiller",
      "Büyük modeller, yüksek bellek ihtiyacı"],
     ["Alan uyarlaması / ince ayar", "Yarı denetimli ince ayar [13]", "Yeni afete az etiketle uyum",
      "Yerel etiket ve ek eğitim gerektirir"]],
    "Bina hasar tespiti yaklaşımlarının karşılaştırması.", widths_cm=[3.3, 4.0, 4.3, 4.4], font_size=8.5, align_right_from=99)

# ----------------------------------------------------------------------------------- 3 veri
R.h1("3. Veri Setleri ve Ön İşleme")
R.h2("3.1. xBD (eğitim ve xBD testi)")
R.p("xBD [1], WorldView-2/3 uydularından alınmış 1024×1024 piksel (yaklaşık 0,5 m/piksel) öncesi/sonrası görüntü "
    "çiftleri ve bina poligonları üzerinde dört düzeyli hasar etiketleri (Ortak Hasar Ölçeği: hasarsız, az hasarlı, "
    "ağır hasarlı, yıkılmış) içerir. Bu projede veri setinin Hugging Face'teki Parquet kopyasının (kshitijrajsharma/"
    "xview2-xbd) train ve test bölümleri kullanılmıştır (yaklaşık 11 GB). Bu bölümler on afet içerir; tier3 ve hold "
    "bölümleri disk ve süre sınırı nedeniyle kullanılmamıştır.")
R.table(["Afet", "Tür", "Eğitim", "Doğrulama", "Test"],
        [["socal-fire", "Yangın", 741, 82, 307], ["hurricane-michael", "Kasırga", 309, 34, 98],
         ["hurricane-florence", "Kasırga / sel", 287, 32, 108], ["hurricane-harvey", "Kasırga / sel", 287, 32, 108],
         ["midwest-flooding", "Sel", 251, 28, 80], ["hurricane-matthew", "Kasırga", 214, 24, 73],
         ["santa-rosa-wildfire", "Yangın", 203, 23, 74], ["mexico-earthquake", "Deprem", 109, 12, 38],
         ["palu-tsunami", "Tsunami / deprem", 102, 11, 42], ["guatemala-volcano", "Volkan", 16, 2, 5],
         ["Toplam", "", 2519, 280, 933]],
        "Kullanılan xBD bölümlerinde afet başına görüntü sayıları (her görüntü 1024×1024).",
        widths_cm=[4.2, 3.4, 2.4, 2.4, 2.4], bold_rows=(10,))
fr = cw["freq"]
R.p("Veri ciddi biçimde dengesizdir. Eğitim setinde piksellerin ", (ek(pct(fr[0]), "si"), "b"), " arka plandır; bina "
    f"piksellerinin büyük çoğunluğu hasarsızdır (tüm piksellerin {ek(pct(fr[1]), 'si')}), az hasarlı, ağır hasarlı ve yıkılmış "
    f"sınıflar ise sırasıyla yalnızca {pct(fr[2], 2)}, {pct(fr[3], 2)} ve {pct(fr[4], 2)} oranındadır. Bağlantılı "
    "bileşen sayımıyla eğitim setinde yaklaşık 68.552 hasarsız, 11.034 az hasarlı, 10.696 ağır hasarlı ve 8.372 "
    "yıkılmış bina bulunmaktadır (Şekil 1).")
R.p("Projenin araştırma sorusu açısından en önemli gözlem, xBD'deki tek deprem olan Meksika depreminin hasar "
    f"açısından neredeyse boş olmasıdır: bu alt kümede {int(eq.iloc[1]['Bina'])} hasarsız binaya karşılık yalnızca "
    f"{int(eq.iloc[2]['Bina'])} az hasarlı, {int(eq.iloc[3]['Bina'])} ağır hasarlı ve {int(eq.iloc[4]['Bina'])} yıkılmış "
    "bina vardır. Yani model deprem hasarını neredeyse hiç görmeden, başka afet türlerinden öğrenmek zorundadır.")
R.figure(os.path.join(FIG, "xbd_tum_dagilim.png"),
         "xBD eğitim setinde afet başına görüntü sayısı (kırmızı: deprem) ve hasar sınıflarına göre yaklaşık bina sayısı.")
R.h3("Ön işleme ve bölme")
R.bullets([
    [("Bölme: ", "b"), "xBD'nin resmî train/test ayrımı korunmuş; train bölümünün %10'u, her afet içinde ayrı ayrı "
     "(katmanlı) ve görüntü bazında ayrılarak doğrulama seti yapılmıştır. Aynı görüntünün parçaları farklı bölümlere "
     "düşmez; bu, veri sızıntısını önler."],
    [("Parçalama: ", "b"), "Her 1024×1024 görüntü dört adet 512×512 parçaya bölünmüştür (10.076 eğitim parçası). "
     "Eğitimde parça konumu ±128 piksel rastgele kaydırılır."],
    [("Biçim dönüşümü: ", "b"), "Parquet içindeki PNG'ler okuma hızı için JPEG (kalite 95) olarak diske çıkarılmış, "
     "OpenCV ile okunmuştur; bu, veri yükleme süresini batch başına 0,67 sn'den GPU'yu bekletmeyecek düzeye indirmiştir."],
    [("Etiketler: ", "b"), "Hasar maskesindeki 0–4 değerleri sınıf olarak kullanılmış; 4'ten büyük "
     "(sınıflandırılmamış) pikseller 255 yapılarak kayıp ve ölçütlerde yok sayılmıştır."],
    [("Normalizasyon ve artırma: ", "b"), "ImageNet ortalama/standart sapmasıyla normalizasyon; yatay/dikey çevirme ve "
     "90° döndürme (öncesi, sonrası ve maskeye aynı), parlaklık/kontrast değişimi (öncesi ve sonrasına ayrı ayrı, çünkü "
     "iki görüntü farklı zamanda çekilmiştir)."],
    [("Dengesizliğe karşı örnekleme: ", "b"), "Hasarlı piksel içeren parçalar 4 kat, hiç bina olmayan parçalar 0,5 kat "
     "ağırlıkla örneklenmiştir (Siamese v2'de ayrıca az hasarlı piksel içeren parçalar 8 kat)."],
])
R.h2("3.2. KATE-CD (Türkiye testi)")
kd = kate_dist.set_index("Bölüm")
R.p("KATE-CD [14], 2023 depreminden etkilenen yedi ilden (Adıyaman, Gaziantep, Hatay, Kahramanmaraş, Kilis, Osmaniye, "
    "Malatya) Maxar Open Data ve Airbus Pléiades görüntülerinden kesilmiş 512×512 piksel öncesi/sonrası çiftlerden "
    "oluşur (0,3–0,5 m/piksel). Etiketler ikilidir: hasarlı binalar elle çizilmiş poligonlarla işaretlenmiştir "
    f"(1 = hasarlı, 0 = hasarsız ya da arka plan). Veri seti {int(kd.loc['train', 'Görüntü'])} eğitim, "
    f"{int(kd.loc['validation', 'Görüntü'])} doğrulama ve {int(kd.loc['test', 'Görüntü'])} test çiftine ayrılmıştır; "
    f"hasarlı piksel oranı sırasıyla %{f(kd.loc['train', 'Hasarlı piksel %'], 2)}, %{f(kd.loc['validation', 'Hasarlı piksel %'], 2)} "
    f"ve {ek('%' + f(kd.loc['test', 'Hasarlı piksel %'], 2), 'dir')} ve her görüntüde en az bir hasarlı bölge vardır.")
R.p("KATE-CD, xBD'den üç açıdan farklıdır ve bu farklar alan kaymasının (domain shift) kaynaklarıdır: (i) öncesi ve "
    "sonrası görüntüler farklı sensör, mevsim ve bakış açısıyla çekilmiştir, renk ve aydınlatma farkı belirgindir; "
    "(ii) kent dokusu çok daha yoğundur ve binalar çok katlıdır; (iii) etiketler dört sınıf yerine ikilidir ve bina "
    "ayak izi yerine hasarlı alanı çevreleyen kaba poligonlar kullanılmıştır. Bu son nedenle KATE-CD'de modelin dört "
    "sınıfı hasarlı (az + ağır + yıkılmış) ve hasarsız (arka plan + hasarsız) olarak birleştirilmiştir. KATE-CD "
    "xBD eğitiminde hiç kullanılmamıştır; eşik seçimi yalnızca doğrulama bölümünde yapılmış, test bölümü yalnızca "
    "raporlama için kullanılmıştır.")
R.figure(os.path.join(FIG, "katecd_ornekler.png"),
         "KATE-CD örnekleri: öncesi, sonrası ve hasarlı alanlar (kırmızı). Öncesi ve sonrası arasındaki renk farkına dikkat ediniz.",
         width_cm=13)

# ----------------------------------------------------------------------------------- 4 yöntem
R.h1("4. Önerilen Yöntem")
R.h2("4.1. Mimari seçiminin gerekçesi")
R.p("Problemin girdisi aynı yerin iki farklı zamandaki görüntüsü, çıktısı ise piksel düzeyinde bir sınıf haritasıdır. "
    "Bu yapı iki mimari karara yol açar:")
R.bullets([
    [("Evrişimli ağ (CNN) ve U-Net: ", "b"), "Hasar yerel ve uzamsal bir olgudur (çatı bütünlüğü, enkaz dokusu, gölge "
     "biçimi). Evrişim katmanlarının yerel bağlantısı ve ağırlık paylaşımı bu tür örüntüleri az parametreyle öğrenir. "
     "Çıktının girdiyle aynı çözünürlükte bir harita olması gerektiğinden, kodlayıcının düşük çözünürlüklü anlamsal "
     "özelliklerini atlama bağlantılarıyla yüksek çözünürlüklü ayrıntılarla birleştiren U-Net [2] seçilmiştir. "
     "Uzun menzilli bağlam gerektiren ardışık veri olmadığı için RNN/LSTM uygun değildir; Transformer tabanlı "
     "modeller ise daha fazla veri ve bellek gerektirdiği için (6 GB GPU) tercih edilmemiştir."],
    [("Siamese (ortak ağırlıklı) kodlayıcı: ", "b"), "Hasar, tek bir görüntünün değil iki görüntü arasındaki ", ("değişimin", "i"),
     " özelliğidir. Öncesi ve sonrası görüntünün aynı kodlayıcıdan (aynı ağırlıklarla) geçirilmesi, iki görüntünün aynı "
     "öznitelik uzayına taşınmasını sağlar; böylece özellik farkı |sonrası − öncesi| anlamlı bir değişim sinyali olur "
     "[4]. Ağırlık paylaşımı ayrıca parametre sayısını iki ayrı kodlayıcıya göre yarıya indirir. Öncesi görüntü, "
     "zaten farklı görünen ama sağlam binaları (ör. çatı rengi) hasarlıdan ayırmayı da kolaylaştırır."],
    [("Önceden eğitilmiş kodlayıcı (transfer öğrenme): ", "b"), "ImageNet [19] ile önceden eğitilmiş ResNet-34 [3], "
     "genel görsel öznitelikleri hazır getirir ve sınırlı veriyle eğitimi hızlandırır. Kodlayıcı ayrıca önce bina "
     "lokalizasyonu görevinde eğitilmiş, hasar modeli bu ağırlıklardan başlatılmıştır."],
])
R.h2("4.2. Model yapısı")
R.figure(os.path.join(FIG, "mimari_siamese_unet.png"), "Siamese U-Net mimarisi. Öncesi ve sonrası görüntü aynı "
         "ResNet-34 kodlayıcıdan geçer; her ölçekte öncesi, sonrası ve mutlak fark özellikleri birleştirilip 1×1 "
         "evrişimle sıkıştırılır ve U-Net kod çözücüye verilir.")
R.bullets([
    [("Kodlayıcı: ", "b"), "ResNet-34, beş ölçekte 64, 64, 128, 256 ve 512 kanallı öznitelik haritaları (1/2–1/32 çözünürlük)."],
    [("Birleştirme: ", "b"), "Her ölçekte [ö, s, |s − ö|] (3c kanal) → 1×1 evrişim + BatchNorm + ReLU → c kanal."],
    [("Kod çözücü: ", "b"), "Beş blok; her blokta 2× en yakın komşu üst örnekleme, atlama bağlantısıyla birleştirme ve "
     "iki adet 3×3 evrişim + BatchNorm + ReLU (256, 128, 64, 32, 16 kanal)."],
    [("Çıkış: ", "b"), "3×3 evrişimle 5 sınıflı logit haritası (arka plan, hasarsız, az, ağır, yıkılmış). Toplam yaklaşık 25 milyon parametre."],
    [("Temel model (baseline): ", "b"), "Aynı ağ, yalnızca sonrası görüntüyle (birleştirme katmanı c → c). Böylece "
     "karşılaştırmada tek fark öncesi görüntünün kullanılıp kullanılmamasıdır."],
])
R.h2("4.3. Eğitim süreci")
R.p("Eğitim üç aşamada yapılmıştır (Kaggle, NVIDIA T4 GPU, karışık hassasiyet FP16):")
R.numbered([
    [("Bina lokalizasyonu: ", "b"), "Yalnızca öncesi görüntüden bina/bina değil bölütlemesi yapan U-Net (ResNet-34). "
     "Kayıp: ikili çapraz entropi + Dice."],
    [("Hasar modelleri: ", "b"), "Baseline ve Siamese, kodlayıcıları lokalizasyon modelinden başlatılarak aynı ayarlarla "
     "eğitilmiştir. Kayıp: sınıf ağırlıklı çapraz entropi + çok sınıflı Dice (arka plan hariç). Sınıf ağırlıkları "
     "1/√frekans ile hesaplanmıştır: " + ", ".join(f(w, 2) for w in cw["weights"]) + "."],
    [("Siamese v2: ", "b"), "Siamese modelden devam eden ikinci tur. Kayıp: ağırlıklı focal kayıp [5] (γ = 1) + Dice "
     "[18]; az hasarlı sınıfın ağırlığı 2 kat, ağır hasarlının 1,3 kat artırılmış; az hasarlı piksel içeren parçalar "
     "8 kat sık örneklenmiştir. Öğrenme oranı 150 adım ısınma sonrası kosinüsle azaltılmıştır."],
])
R.table(["Hiperparametre", "Lokalizasyon", "Baseline / Siamese", "Siamese v2"],
        [["Optimizasyon", "AdamW [17]", "AdamW", "AdamW"],
         ["Öğrenme oranı", "3·10⁻⁴ (OneCycle)", "3·10⁻⁴ (OneCycle)", "2·10⁻⁴ → 10⁻⁶ (kosinüs)"],
         ["Ağırlık azaltımı", "10⁻⁴", "10⁻⁴", "10⁻⁴"],
         ["Batch / parça boyutu", "12 / 512×512", "8 / 512×512", "8 / 512×512"],
         ["Epoch × örnek", "16 × 2.400", "12 × 2.400", "18 × 2.400 (40 dk bütçe)"],
         ["Kayıp", "BCE + Dice", "Ağırlıklı CE + Dice", "Ağırlıklı focal (γ=1) + Dice"],
         ["Başlangıç", "ImageNet", "Lokalizasyon kodlayıcısı", "Siamese (Adım 6)"],
         ["Eğitim süresi (T4)", "~20 dk", "~17 / ~24 dk", "~36 dk"]],
        "Eğitim hiperparametreleri.", widths_cm=[3.6, 3.6, 4.0, 4.6], font_size=9)
R.p("Model seçimi her epoch sonunda doğrulama setindeki yarışma skoruna göre yapılmıştır. Ölçüt, xView2 yarışmasındaki "
    "gibi 0,3 × lokalizasyon F1 + 0,7 × hasar F1'dir; hasar F1, bina piksellerinde dört hasar sınıfının F1 "
    "değerlerinin ", ("harmonik ortalamasıdır", "i"), ". Harmonik ortalama, en kötü sınıfı en çok cezalandırdığı için "
    "dengesiz veride çoğunluk sınıfını iyi tahmin edip azınlık sınıfları ihmal eden bir modelin yüksek skor almasını "
    "engeller.")
R.p(("Sınıf kalibrasyonu: ", "b"), "Argmax kararı çoğunluk sınıfına (hasarsız) kayma eğilimindedir. Bu nedenle doğrulama "
    "setinde, hasar sınıflarının logit'lerine eklenen sabit kaydırmalar koordinat aramasıyla harmonik F1'i en "
    "yükseltecek şekilde seçilmiş ve teste olduğu gibi uygulanmıştır (bina var/yok kararı değişmez). Siamese v2 için "
    f"bulunan kaydırmalar (hasarsız, az, ağır, yıkılmış) = ({', '.join(f(b, 1) for b in bias['siamese_v2'])}).")
R.h2("4.4. Türkiye'ye aktarım: radyometrik normalizasyon ve ince ayar")
R.bullets([
    [("Eşik seçimi: ", "b"), "Modelin hasar olasılığı P(az) + P(ağır) + P(yıkılmış) olarak alınmış; hasarlı kararı için "
     "eşik KATE-CD doğrulama bölümünde 0,05–0,995 aralığında F1'i en yükselten değer olarak seçilmiştir."],
    [("Histogram eşleme: ", "b"), "Öncesi görüntünün her renk kanalının dağılımı sonrası görüntününkine eşlenmiştir. "
     "Amaç, sensör ve mevsim kaynaklı renk farkının Siamese model tarafından “değişim” olarak algılanmasını önlemektir."],
    [("Test zamanı artırma (TTA): ", "b"), "Görüntü, yatay ve dikey çevrilmiş hâlleriyle birlikte tahmin edilip olasılıklar ortalanmıştır."],
    [("Az etiketle ince ayar: ", "b"), "Model, KATE-CD eğitim bölümünün %10'u (40), %25'i (101) ve %100'ü (404 görüntü) "
     "ile ince ayarlanmıştır. Beş sınıflı çıktı korunmuş, ikili etiketle eğitim için “hasarlı” logit'i "
     "log P(hasarlı) − log P(hasarsız) üzerinden ikili çapraz entropi + Dice kaybı kullanılmıştır. Her deneyde 1.200 "
     "güncelleme (batch 4, 384×384 rastgele kırpma, çevirme/döndürme ve görüntü başına ayrı renk artırması), AdamW "
     "ve kosinüs öğrenme oranı kullanılmıştır. Karşılaştırma için aynı deneyler yalnızca ImageNet ile başlatılan "
     "modellerle ve yalnızca sonrası görüntüyü kullanan mimariyle tekrarlanmıştır. Her ayar üç farklı tohumla "
     "(farklı veri alt kümesi ve başlangıç) çalıştırılmıştır (RTX 4050 Laptop GPU)."],
])

# ----------------------------------------------------------------------------------- 5 sonuçlar
R.h1("5. Deneysel Sonuçlar")
R.h2("5.1. Bina lokalizasyonu")
R.p(f"Lokalizasyon U-Net'i 16 epoch sonunda doğrulama setinde piksel düzeyinde F1 = {f(best_loc['f1'])} ve IoU = "
    f"{f(best_loc['iou'])} değerine ulaşmıştır (kesinlik {f(best_loc['precision'])}, duyarlılık {f(best_loc['recall'])}). "
    f"Kayıp düzenli biçimde azalmış, doğrulama F1'i son epoch'lara kadar yükselmeye devam etmiştir (Şekil {R.n_fig + 1}). Bu "
    "modelin kodlayıcısı hasar modellerinin başlangıç noktası olarak kullanılmıştır.")
R.figure(os.path.join(FIG, "loc_egriler.png"), "Lokalizasyon U-Net'i: eğitim kaybı ve doğrulama F1/IoU eğrileri.", width_cm=14)

R.h2("5.2. xBD üzerinde hasar tespiti")
R.p(f"Tablo {R.n_tab + 1}, üç modelin xBD test setindeki (933 görüntü, hiçbir model seçimi kararında kullanılmamıştır) sonuçlarını "
    "vermektedir. Tüm modellerde doğrulama setinde bulunan sınıf kalibrasyonu uygulanmıştır.")
rows = []
for name, lab in (("baseline", "Baseline (sadece sonrası)"), ("siamese", "Siamese"), ("siamese_v2", "Siamese v2")):
    r = T.loc[name]
    rows.append([lab, f(r["score"]), f(r["loc_f1"]), f(r["dmg_f1"]), f(r["f1_hasarsiz"]), f(r["f1_az"]),
                 f(r["f1_agir"]), f(r["f1_yikilmis"]), f(r["bin_f1"])])
R.table(["Model", "Skor", "Lok. F1", "Hasar F1", "Hasarsız", "Az", "Ağır", "Yıkılmış", "İkili F1"], rows,
        "xBD test sonuçları (kalibre). Skor = 0,3·Lok. F1 + 0,7·Hasar F1; sınıf sütunları F1 değerleridir; ikili F1, "
        "hasarlı (az+ağır+yıkılmış) ile hasarsız ayrımıdır.", widths_cm=[3.6, 1.4, 1.5, 1.6, 1.6, 1.3, 1.3, 1.6, 1.5],
        font_size=9, bold_rows=(2,))
R.p(("Öncesi görüntünün katkısı. ", "b"), f"Aynı mimaride yalnızca öncesi görüntünün eklenmesi skoru {ek(f(t_base['score']), 'den')} "
    f"{ek(f(t_siam['score']), 'e')}, hasar F1'ini {ek(f(t_base['dmg_f1']), 'den')} {ek(f(t_siam['dmg_f1']), 'e')} çıkarmıştır. Katkı en çok "
    f"az hasarlı ({f(t_base['f1_az'])} → {f(t_siam['f1_az'])}) ve ağır hasarlı ({f(t_base['f1_agir'])} → "
    f"{f(t_siam['f1_agir'])}) sınıflardadır; yıkılmış binalar ise tek görüntüden de büyük ölçüde tanınabilmektedir "
    f"({f(t_base['f1_yikilmis'])} → {f(t_siam['f1_yikilmis'])}). Lokalizasyon F1'inin de yükselmesi "
    f"({f(t_base['loc_f1'])} → {f(t_siam['loc_f1'])}), binaların afet öncesi görüntüde (enkaz, su, duman olmadan) "
    "daha net görülebilmesiyle açıklanabilir. Bu sonuç, Siamese değişim tespiti mimarisinin seçimini doğrudan desteklemektedir.")
R.p(("Siamese v2'nin katkısı. ", "b"), f"Focal kayıp, az hasarlı sınıfa ek ağırlık ve hedefli örnekleme ile yapılan ikinci "
    f"tur, en zayıf sınıf olan az hasarlıda F1'i {ek(f(t_siam['f1_az']), 'den')} {ek(f(t_v2['f1_az']), 'e')} yükseltmiş ve test "
    f"skorunu {ek(f(t_v2['score']), 'e')} çıkarmıştır. Kalibrasyonsuz (ham argmax) Siamese v2 skoru {ek(f(t_v2_raw['score']), 'dir')}; "
    f"yani doğrulamada seçilen sınıf kaydırmaları testte {f(t_v2['score'] - t_v2_raw['score'], 3)} puan kazandırmıştır. "
    "Karşılaştırma için xView2 yarışmasının birincisi, büyük kodlayıcılardan oluşan bir topluluk ve çok daha uzun "
    "eğitimle yaklaşık 0,80 skora ulaşmıştır [9]; tek bir ResNet-34 ve toplam bir saatin altında eğitimle elde edilen "
    f"{f(t_v2['score'])} rekabetçi bir sonuçtur.")
R.figure(os.path.join(FIG, "hasar_egriler.png"), "Baseline ve Siamese modellerinin eğitim kaybı, doğrulama skoru ve "
         "doğrulama hasar F1 eğrileri (12 epoch).")
R.figure(os.path.join(FIG, "v2_ogrenme_egrisi.png"), "Siamese (1–12. epoch) ve ondan devam eden Siamese v2'nin "
         "doğrulama skoru ve az hasarlı sınıf F1'i.")
cmn = cm4.to_numpy(dtype=float)
cmn = cmn / cmn.sum(1, keepdims=True)
R.p(("Karışıklık matrisi. ", "b"), f"{ek(f'Şekil {R.n_fig + 1}', 'de')} bina piksellerinde hasarsız sınıfın {ek(pct(cmn[0, 0]), 'si')}, yıkılmış sınıfın "
    f"{ek(pct(cmn[3, 3]), 'si')} doğru sınıflandırılmıştır. En büyük hata kaynağı az hasarlı binaların {ek(pct(cmn[1, 0]), 'sinin')} "
    f"hasarsız, {ek(pct(cmn[1, 2]), 'sinin')} ağır hasarlı tahmin edilmesidir; ağır hasarlıların da {ek(pct(cmn[2, 1]), 'si')} az "
    "hasarlı olarak tahmin edilmiştir. Hataların büyük çoğunluğu komşu sınıflar arasındadır: model hasar sırasını "
    "öğrenmiş, ancak ara sınıfların sınırında kararsız kalmaktadır. Bu, etiketlerin kendisinin de öznel olduğu ara "
    "sınıflar için beklenen bir durumdur.")
R.figure(os.path.join(FIG, "test_karisiklik_matrisi.png"), "Siamese v2 karışıklık matrisleri (xBD test, satır bazında "
         "normalize). Sol: bina pikselleri, dört hasar sınıfı. Sağ: tüm pikseller, arka plan dahil.")
bd = by_dis.copy()
bd["afet"] = bd["afet"].str.split("/").str[-1]
bd = bd.sort_values("score", ascending=False)
R.table(["Afet", "Parça", "Skor", "Lok. F1", "Hasar F1", "İkili F1"],
        [[r["afet"], int(r["parca"]), f(r["score"]), f(r["loc_f1"]), f(r["dmg_f1"]), f(r["bin_f1"])] for _, r in bd.iterrows()],
        "Siamese v2'nin afet bazında xBD test sonuçları.", widths_cm=[4.4, 1.8, 1.8, 1.8, 2.0, 2.0], font_size=9)
mex = bd[bd["afet"] == "mexico-earthquake"].iloc[0]
hf = bd[bd["afet"].str.contains("hurricane|fire")]
R.p(("Afet bazında sonuçlar ve deprem. ", "b"), "Afet bazındaki hasar F1 değerleri, bazı afetlerde bazı hasar sınıflarının "
    "test setinde hemen hiç bulunmaması nedeniyle (harmonik ortalamada tek bir sıfır F1 tüm ortalamayı sıfırlar) dikkatle "
    "yorumlanmalıdır. Örneğin Meksika depreminin test bölümünde 5.500 hasarsız binaya karşılık yalnızca 58 az hasarlı, "
    "22 ağır hasarlı ve 1 yıkılmış bina vardır. Yine de ikili F1 açıkça göstermektedir ki model deprem hasarını "
    f"bulamamaktadır: Meksika depreminde ikili F1 yalnızca {ek(f(mex['bin_f1']), 'dir')}; kasırga ve yangınlarda ise "
    f"{f(hf['bin_f1'].min())}–{f(hf['bin_f1'].max())} aralığındadır. {ek(f'Şekil {R.n_fig + 1}', 'de')}ki örneklerde, Meksika'da ağır hasarlı olarak etiketlenmiş büyük yapıların tepeden "
    "bakıldığında sağlam göründüğü ve modelin bunları hasarsız olarak sınıflandırdığı görülmektedir. Kasırga "
    "örneklerinde ise model, binanın çevresindeki sel suyunu ağır hasarın işareti olarak kullanmaktadır. Yani xBD'de "
    "öğrenilen “hasar” kavramının önemli bir kısmı yapısal değil bağlamsaldır (su, yanık alan, enkaz). Bu gözlem, "
    "Türkiye testindeki düşük başarının da ana nedenlerinden biridir.")
R.figure(os.path.join(FIG, "test_ornekler.png"), "xBD test örnekleri (üstte iki Meksika depremi, altta iki Harvey "
         "kasırgası parçası). Renkler: yeşil hasarsız, sarı az hasarlı, turuncu ağır hasarlı, kırmızı yıkılmış.")

R.h2("5.3. Kahramanmaraş'ta zero-shot sonuçlar")
names = {"baseline": "Baseline (sadece sonrası)", "siamese": "Siamese", "siamese_v2": "Siamese v2"}
R.p(f"xBD ile eğitilmiş modeller hiçbir Türkiye verisi görmeden KATE-CD test bölümünde ölçülmüştür (Tablo {R.n_tab + 1}). "
    "Ölçütler hasarlı sınıf için piksel düzeyinde kesinlik (P), duyarlılık (R), F1 ve IoU'dur. Ayrıca, KATE-CD'nin "
    "kaba poligon etiketleri ile modelin bina biçimli tahminleri arasındaki biçim farkını cezalandırmayan bir "
    "bölge ölçütü raporlanmıştır: bir gerçek hasar bölgesinin en az %25'i tahminle örtüşüyorsa “bulunmuş”, "
    "tahmin edilen bir bölgenin en az %25'i gerçek hasarın içindeyse “doğru” sayılır.")
R.table(["Model", "Ayar", "Eşik", "P", "R", "F1", "IoU", "Bölge F1"],
        [[names[r["model"]], r["ayar"], f(r["esik"], 3), f(r["precision"]), f(r["recall"]), f(r["f1"]), f(r["iou"]),
          f(r["bolge_f1"])] for _, r in zs.iterrows()],
        "KATE-CD test bölümünde zero-shot sonuçlar. Eşikler yalnızca doğrulama bölümünde seçilmiştir; “hist”: öncesi "
        "görüntüye histogram eşleme, TTA: çevirmeli test zamanı artırma.",
        widths_cm=[3.4, 3.3, 1.3, 1.3, 1.3, 1.3, 1.3, 1.6], font_size=8.5)
R.p("Üç önemli gözlem vardır:")
R.numbered([
    [("Model hasarı “her yerde” görüyor. ", "b"), f"Eğitimdeki argmax kuralıyla Siamese v2'nin duyarlılığı "
     f"{f(zs_v2_arg['recall'])} olmasına rağmen kesinliği yalnızca {ek(f(zs_v2_arg['precision']), 'dir')}: hasarlı "
     "olarak işaretlenen her 20 pikselden yalnızca biri gerçekten hasarlıdır. Doğrulamada seçilen eşikler 0,95–0,98 gibi "
     "çok yüksek değerlerdir; yani modelin hasar olasılıkları Türkiye görüntülerinde sistematik olarak şişkindir."],
    [("Yanlış alarmların önemli bir kaynağı radyometrik farktır. ", "b"), "Öncesi görüntünün renk dağılımı sonrasına "
     f"eşlendiğinde Siamese v2'nin F1'i {ek(f(zs_v2_thr['f1']), 'den')} {ek(f(zs_v2_hist['f1']), 'e')}, kesinliği "
     f"{ek(f(zs_v2_thr['precision']), 'den')} {ek(f(zs_v2_hist['precision']), 'e')} çıkmıştır; Siamese'de de F1 {ek(f(zs_s1_thr['f1']), 'den')} "
     f"{ek(f(zs_s1_hist['f1']), 'e')} yükselmiştir. KATE-CD'de öncesi ve sonrası görüntüler farklı sensör ve mevsimlerden "
     "geldiği için Siamese model renk farkını değişim, değişimi de hasar olarak yorumlamaktadır. "
     + (f"Normalizasyon olmadan Siamese v2, öncesi görüntüyü hiç kullanmayan baseline'dan bile kötüdür "
        f"(F1 {f(zs_v2_thr['f1'])} ve {f(zs_base_thr['f1'])}); yani öncesi görüntü, xBD'de en büyük avantaj iken "
        "Türkiye'de normalizasyon yapılmazsa bir dezavantaja dönüşmektedir."
        if zs_v2_thr['f1'] < zs_base_thr['f1'] else
        f"Normalizasyon olmadan baseline F1'i {ek(f(zs_base_thr['f1']), 'dir')}.")],
    [("xBD'de daha iyi olan model Türkiye'de daha iyi değil. ", "b"), "xBD testinde Siamese v2 her açıdan Siamese'den "
     "üstünken, Kahramanmaraş'ta Siamese (v1) daha iyi sonuç vermektedir. Siamese v2'nin ek eğitim turu, modeli xBD'nin "
     "dağılımına (ABD'deki kasırga/yangın görüntüleri) daha çok uydurmuş ve aktarılabilirliği azaltmıştır. Bu, kaynak alanda "
     "ölçülen başarının hedef alandaki başarının iyi bir göstergesi olmadığını göstermektedir."],
])
R.figure(os.path.join(FIG, "katecd_zero_shot.png"), "Zero-shot piksel F1 değerleri (KATE-CD test).", width_cm=12)

# ----------------------------------------------------------------------------------- 5.4 ince ayar
CFG = [("siamese", "xbd", "Siamese · xBD ön eğitimli"), ("siamese", "imagenet", "Siamese · sadece ImageNet"),
       ("post", "xbd", "Sadece sonrası · xBD ön eğitimli"), ("post", "imagenet", "Sadece sonrası · sadece ImageNet")]
gs = fs.groupby(["model", "baslangic", "oran"]).agg(f1=("f1", "mean"), sd=("f1", "std"), bf1=("bolge_f1", "mean"),
                                                    P=("precision", "mean"), Rc=("recall", "mean"))
oranlar = sorted(fs["oran"].unique())
n_img = fs.groupby("oran")["goruntu"].first()
piv = fs.pivot_table(index=["oran", "tohum"], columns=["model", "baslangic"], values="f1")


def fark(oran, a, b):
    d = (piv.loc[oran][a] - piv.loc[oran][b]).to_numpy()
    return d.mean(), int((d > 0).sum()), len(d)


best = gs.loc[("siamese", "xbd", 1.0)]
d_img = fark(1.0, ("siamese", "xbd"), ("siamese", "imagenet"))
d_post = fark(1.0, ("siamese", "xbd"), ("post", "xbd"))
d_img25 = fark(0.25, ("siamese", "xbd"), ("siamese", "imagenet"))
low = gs.xs(0.1, level="oran")["f1"]
sd_rng = (gs["sd"].min(), gs["sd"].max())
curves = pd.read_csv(os.path.join(RK, "ince_ayar_egriler.csv"))
c100 = curves[np.isclose(curves["oran"], 1.0)].groupby(["model", "baslangic", "adim"])["val_f1"].mean()
first = c100.xs(c100.index.get_level_values("adim").min(), level="adim")

R.h2("5.4. Az sayıda Türkiye etiketiyle ince ayar")
R.p("Zero-shot sonuçlar, xBD'de öğrenilen hasar bilgisinin Türkiye'ye doğrudan aktarılamadığını göstermiştir. Bu "
    "bölümde açığın ne kadar yerel etiketle kapatılabileceği ölçülmüştür (yöntem: Bölüm 4.4). "
    f"Tablo {R.n_tab + 1}, dört ayarın üç tohum üzerinden ortalama test F1 değerlerini, Şekil {R.n_fig + 1} ise etiketli "
    "görüntü sayısına göre değişimini vermektedir. Aynı tohumda dört ayar aynı eğitim alt kümesini kullandığı için "
    "ayarlar tohum bazında eşleştirilerek de karşılaştırılmıştır.")
R.table(["Model · başlangıç"] + [f"{int(n_img[o])} görüntü (%{int(round(o * 100))})" for o in oranlar],
        [[lab] + [f"{f(gs.loc[(m, i, o), 'f1'])} ± {f(gs.loc[(m, i, o), 'sd'])}" for o in oranlar] for m, i, lab in CFG],
        f"KATE-CD test bölümünde ince ayar sonrası piksel F1 (hasarlı sınıf), üç tohumun ortalaması ± standart sapması. "
        f"Karşılaştırma için en iyi zero-shot F1 = {f(zs_best['f1'])}.",
        widths_cm=[5.2, 3.6, 3.6, 3.6], font_size=9)
R.figure(os.path.join(FIG, "katecd_ince_ayar.png"), "Etiketli KATE-CD görüntü sayısına göre test F1 (ortalama ± "
         "standart sapma, 3 tohum). Kesikli çizgi: Türkiye verisi kullanılmadan elde edilen en iyi sonuç.", width_cm=12.5)
R.numbered([
    [("Yerel etiketin etkisi çok büyüktür. ", "b"), f"Yalnızca {int(n_img[0.1])} görüntüyle bütün ayarlar F1 "
     f"{f(low.min())}–{f(low.max())} aralığına ulaşmıştır; bu, en iyi zero-shot sonucunun ({f(zs_best['f1'])}) yaklaşık "
     f"{f(low.mean() / zs_best['f1'], 1)} katıdır. Tüm eğitim bölümüyle ({int(n_img[1.0])} görüntü) en iyi ayar olan "
     f"xBD ön eğitimli Siamese, F1 {f(best['f1'])} ± {f(best['sd'])}, kesinlik {f(best['P'])}, duyarlılık "
     f"{f(best['Rc'])} ve bölge F1 {f(best['bf1'])} değerine ulaşmıştır."],
    [("Yeterli yerel veriyle öncesi görüntü ve xBD ön eğitimi faydalıdır. ", "b"),
     f"{int(n_img[1.0])} görüntüde xBD ön eğitimli Siamese, aynı alt kümeyle eğitilen ImageNet başlangıçlı Siamese'i "
     f"{d_img[2]} tohumun {ek(str(d_img[1]), 'sinde')} (ortalama fark +{f(d_img[0])}), yalnızca "
     f"sonrası görüntüyü kullanan modeli {d_post[2]} tohumun {ek(str(d_post[1]), 'sinde')} "
     f"(+{f(d_post[0])}) geçmiştir. Bu, xBD'de doğrulanan mimari tercihinin Türkiye'de de geçerli olduğunu "
     "göstermektedir; ancak bu avantaj ancak model yerel veriyle uyarlandıktan sonra ortaya çıkmaktadır."],
    [("Az veride ayarlar arasındaki farklar belirsizdir. ", "b"),
     f"{int(n_img[0.1])} ve {int(n_img[0.25])} görüntüde ayarlar arasındaki farklar, tohumlar arası standart sapmayla "
     f"({f(sd_rng[0], 2)}–{f(sd_rng[1], 2)}) aynı büyüklüktedir; {int(n_img[0.25])} görüntüde ImageNet başlangıçlı "
     f"Siamese, xBD başlangıçlıdan ortalama {f(-d_img25[0])} daha iyidir. Olası bir açıklama, xBD'de öğrenilen "
     "bağlamsal hasar ipuçlarının (su, yanık alan) az sayıda örnekle yeniden ayarlanmasının zor olmasıdır; ancak "
     "38 görüntülük test bölümüyle bu farkların anlamlı olduğu söylenemez."],
])
R.p(f"Doğrulama eğrileri (Şekil {R.n_fig + 1}), ön eğitimin uyarlamayı hızlandırdığını göstermektedir: ilk "
    f"değerlendirmede (200. adım) xBD ön eğitimli modellerin doğrulama F1'i {f(first[('siamese', 'xbd')])} ve "
    f"{f(first[('post', 'xbd')])} iken ImageNet başlangıçlı Siamese {f(first[('siamese', 'imagenet')])} düzeyindedir. "
    "Eğrilerdeki sıralama test sıralamasıyla aynı değildir (doğrulamada yalnızca sonrası modeller öndedir); 44 ve 38 "
    "görüntülük doğrulama ve test bölümleri ölçümleri gürültülü kılmaktadır. Bu nedenle sonuçlar tek tohum yerine üç "
    "tohumun ortalaması olarak raporlanmıştır.")
R.figure(os.path.join(FIG, "katecd_ogrenme_egrileri.png"), "KATE-CD ince ayarında doğrulama F1 eğrileri (%100 veri, "
         "üç tohumun ortalaması).", width_cm=12.5)
if demo is not None:
    R.p("Demo ve nitel karşılaştırma için en iyi ayar (xBD ön eğitimli Siamese, tüm eğitim bölümü, tohum 0) yeniden "
        f"eğitilip kaydedilmiştir. Bu modelin test sonuçları: F1 {f(demo['f1'])}, kesinlik {f(demo['precision'])}, "
        f"duyarlılık {f(demo['recall'])}, IoU {f(demo['iou'])} ve bölge F1 {f(demo['bolge_f1'])} (eşik "
        f"{f(demo['esik'], 3)}, doğrulamada seçilmiştir). {ek(f'Şekil {R.n_fig + 1}', 'de')}, zero-shot modelin kalabalık "
        "kent dokusunda dağınık yanlış alarmlar ürettiği ve küçük hasarları kaçırdığı, ince ayarlı modelin ise hasarlı "
        "bölgeleri doğru yerde ve KATE-CD poligonlarına benzer biçimde işaretlediği görülmektedir.")
R.figure(os.path.join(FIG, "katecd_nitel_karsilastirma.png"), "KATE-CD test örneklerinde zero-shot (Siamese v2 + "
         "histogram eşleme) ve ince ayarlı modelin tahminleri. Satırlar en çok hasarlıdan en az hasarlıya sıralanmıştır.",
         width_cm=12.5)

# ----------------------------------------------------------------------------------- 6 hata analizi
ha = pd.read_csv(os.path.join(RK, "hata_analizi.csv")).set_index("model")
hg = pd.read_csv(os.path.join(RK, "hata_analizi_gruplar.csv"))
gb = pd.read_csv(os.path.join(RK, "goruntu_bazinda.csv"))
FT, Z1, Z2 = "İnce ayarlı (Siamese v2 + KATE-CD)", "Zero-shot Siamese + hist", "Zero-shot Siamese v2 + hist"
ft_img = gb[gb["model"] == FT]
hist_gain = [zs_s1_hist["f1"] - zs_s1_thr["f1"], zs_v2_hist["f1"] - zs_v2_thr["f1"]]
zs_arg = zs[zs["ayar"].str.startswith("argmax")]
bad = ft_img[ft_img["f1"] < 0.2]
grp = hg.pivot(index="grup", columns="model", values="f1")
grp_n = hg.groupby("grup")["goruntu"].first()
G_ORDER = ["küçük (<%2)", "orta (%2-5)", "büyük (>%5)"]

R.h1("6. Hata Analizi ve Tartışma")
R.h2("6.1. Zero-shot başarısızlığının nedenleri")
R.p("Kahramanmaraş'taki düşük zero-shot başarısının tek bir nedeni yoktur; deneyler dört etkeni birbirinden "
    "ayırmayı sağlamaktadır:")
R.numbered([
    [("Öğrenilen hasar kavramı bağlamsaldır. ", "b"), "xBD'deki hasarlı binaların büyük çoğunluğu kasırga, sel ve "
     "yangından gelir; bu afetlerde hasar çoğunlukla çevredeki su, yanık alan ya da dağılmış çatı malzemesiyle "
     "birlikte görülür. xBD'deki tek depremde (Meksika) modelin ikili F1'i yalnızca "
     f"{ek(f(mex['bin_f1']), 'dir')} (Bölüm 5.2). Dikey (nadir) uydu görüntüsünde yalnızca çatı görüldüğü için "
     "katları çöken ama çatısı bütün kalan betonarme binalar sağlam görünebilir [10]; bu tür hasar xBD'de neredeyse "
     "hiç yoktur."],
    [("Radyometrik fark yanlış alarm üretir. ", "b"), "Öncesi ve sonrası görüntülerin farklı sensör ve mevsimden "
     "gelmesi Siamese modelin değişim sinyalini bozmaktadır. Basit bir histogram eşleme Siamese modellerin F1 "
     f"değerini {f(min(hist_gain), 2)}–{f(max(hist_gain), 2)} puan artırmıştır "
     "(Bölüm 5.3)."],
    [("Yanlış alarmlar gerçektir, etiket biçiminden kaynaklanmaz. ", "b"), "Etiketlerin kaba poligon olması piksel "
     "ölçütünü olumsuz etkileyebileceği için yanlış pozitif pikseller, gerçek hasar bölgesine uzaklıklarına göre "
     f"ayrılmıştır (Tablo {R.n_tab + 1}). Zero-shot Siamese'de yanlış pozitiflerin yalnızca "
     f"{ek(pct(ha.loc[Z1, 'fp_sinir_payi'], 0), 'si')} gerçek hasarın 10 piksel (yaklaşık 3–5 m) yakınındadır; geri "
     "kalanı hasarsız binalar, yollar ve açık alanlar üzerindeki gerçek yanlış alarmlardır."],
    [("Hasarlı bölgelerin bir kısmı hiç görülmemektedir. ", "b"), "Zero-shot Siamese v2'nin kaçırdığı hasarlı "
     f"piksellerin {ek(pct(ha.loc[Z2, 'fn_hic_bulunmayan_payi'], 0), 'si')}, tek bir pikseli bile bulunamamış "
     "bölgelere aittir. Model bu yapıları hasarlı olarak tanımamaktadır; bu, 1. maddedeki kavram farkıyla "
     "uyumludur."],
])
R.table(["Model", "Piksel F1", "FP'lerin sınırdaki payı", "Sınır hariç F1", "Hiç bulunamayan FN payı",
         "Görüntü başına medyan F1"],
        [[lab, f(ha.loc[k, "f1"], 2), pct(ha.loc[k, "fp_sinir_payi"], 0), f(ha.loc[k, "f1_sinir_haric"], 2),
          pct(ha.loc[k, "fn_hic_bulunmayan_payi"], 0), f(ha.loc[k, "goruntu_f1_medyan"], 2)]
         for k, lab in ((Z1, "Zero-shot Siamese + hist"), (Z2, "Zero-shot Siamese v2 + hist"),
                        (FT, "İnce ayarlı Siamese v2"))],
        "KATE-CD test bölümünde hata dökümü. “Sınırdaki pay”: gerçek hasar bölgesine en fazla 10 piksel uzaklıktaki "
        "yanlış pozitiflerin oranı; “sınır hariç F1”: bu pikseller yok sayıldığında F1; “hiç bulunamayan FN payı”: "
        "kaçırılan hasarlı piksellerden, hiçbir pikseli tahmin edilmemiş bölgelere ait olanların oranı.",
        widths_cm=[4.2, 1.8, 2.6, 2.0, 2.8, 2.6], font_size=8.5, bold_rows=(2,))
R.h2("6.2. İnce ayar sonrası kalan hatalar")
R.p("İnce ayarlı modelde hataların niteliği değişmektedir. Yanlış pozitiflerin "
    f"{ek(pct(ha.loc[FT, 'fp_sinir_payi'], 0), 'si')} artık gerçek hasar bölgelerinin hemen kenarındadır: model doğru "
    "binayı bulmakta, ancak sınırını etiketten biraz farklı çizmektedir. Bu sınır pikselleri yok sayıldığında F1 "
    f"{ek(f(ha.loc[FT, 'f1']), 'den')} {ek(f(ha.loc[FT, 'f1_sinir_haric']), 'e')} çıkmaktadır; piksel F1 ile bölge F1 "
    f"({f(demo['bolge_f1'])}) arasındaki fark da aynı etkiyi yansıtır. Kalan hataların asıl kaynağı küçük ve dağınık "
    f"hasarlardır (Tablo {R.n_tab + 1}): hasar oranı %2'nin altındaki {int(grp_n['küçük (<%2)'])} görüntüde F1 "
    f"{ek(f(grp.loc['küçük (<%2)', FT], 2), 'dir')}, %5'in üzerindeki {int(grp_n['büyük (>%5)'])} görüntüde ise "
    f"{ek(f(grp.loc['büyük (>%5)', FT], 2), 'dir')}. Test görüntülerinin {len(bad)} tanesinde F1 0,2'nin altında "
    f"kalmıştır; bunların tamamında hasar oranı en fazla {ek(pct(bad['hasar_orani'].max(), 1), 'dir')} "
    f"ve model hasarlı alanların neredeyse hiçbirini işaretlememiştir (tahmin oranı en fazla "
    f"{pct(bad['tahmin_orani'].max(), 2)}). Yani model büyük enkaz alanlarını güvenilir biçimde bulmakta, tek tük "
    "hasarlı binaları ise kaçırmaktadır; afet müdahalesi açısından bu, en yoğun hasarın görüldüğü bölgelerin "
    "önceliklendirilmesi için kullanılabilir ancak tek tek bina sayımı için yeterli olmayan bir başarıdır.")
R.table(["Hasar oranı grubu", "Görüntü", "Zero-shot Siamese + hist", "Zero-shot Siamese v2 + hist", "İnce ayarlı"],
        [[g, int(grp_n[g]), f(grp.loc[g, Z1], 2), f(grp.loc[g, Z2], 2), f(grp.loc[g, FT], 2)] for g in G_ORDER],
        "Görüntüdeki hasarlı piksel oranına göre gruplanmış piksel F1 (KATE-CD test).",
        widths_cm=[3.6, 1.8, 3.6, 3.8, 2.6], font_size=9)
R.h2("6.3. Ölçümlerin güvenilirliği ve sınırlılıklar")
R.bullets([
    [("Küçük değerlendirme setleri: ", "b"), "KATE-CD doğrulama ve test bölümleri 44 ve 38 görüntüdür. Tohumlar arası "
     f"standart sapma {f(sd_rng[0], 2)}–{f(sd_rng[1], 2)} düzeyindedir ve doğrulama ile test sıralamaları her zaman "
     "aynı değildir. Bu nedenle tek bir tohuma ya da tohumlar arası değişkenlikten küçük farklara dayanarak sonuç "
     "çıkarılmamıştır."],
    [("Zero-shot tanımı: ", "b"), "Zero-shot modeller hiçbir Türkiye görüntüsüyle eğitilmemiştir; ancak karar eşiği "
     f"44 etiketli KATE-CD doğrulama görüntüsünde seçilmiştir. Eşik seçilmeden (argmax) F1 {f(zs_arg['f1'].min(), 2)}–"
     f"{f(zs_arg['f1'].max(), 2)} düzeyindedir."],
    [("Aynı depremden bölümler: ", "b"), "KATE-CD'nin eğitim ve test bölümleri aynı depremden ve aynı illerdendir; "
     "ince ayar sonuçları başka bir depreme değil, aynı depremin farklı bölgelerine genellemeyi ölçmektedir."],
    [("İkili ve kaba etiketler: ", "b"), "KATE-CD'de hasar derecesi bulunmadığı için modelin dört sınıflı hasar "
     "tahmini Türkiye'de doğrulanamamıştır; demo bu nedenle Türkiye için ikili harita üretir."],
    [("Hesaplama ve veri bütçesi: ", "b"), "xBD'nin tier3 ve hold bölümleri kullanılmamış, eğitim Kaggle'ın T4 GPU'su "
     "ve oturum süresiyle sınırlı kalmıştır; tek ve görece küçük bir kodlayıcı (ResNet-34) kullanılmıştır. KATE-CD "
     "makalesindeki [14] referans sonuçlarla doğrudan karşılaştırma yapılamamıştır."],
])

# ----------------------------------------------------------------------------------- 7 demo
R.h1("7. Canlı Demo")
R.p("Eğitilen modeller, yerel bilgisayarda internet bağlantısı gerektirmeden çalışan bir Gradio [20] web arayüzüne "
    "dönüştürülmüştür (app/app.py). Kullanıcı afet öncesi ve sonrası görüntüyü yükler ya da arayüzdeki "
    "Kahramanmaraş örneklerinden (KATE-CD test bölümü; eğitimde hiç kullanılmamış, hasar oranı %0,5 ile %11,6 "
    "arasında değişen beş görüntü) birini seçer; ardından modeli seçip “Hasarı tespit et” düğmesine basar.")
R.bullets([
    [("Modeller: ", "b"), "Türkiye'ye uyarlanmış Siamese (KATE-CD ile ince ayarlı, ikili hasar haritası), yalnızca xBD ile "
     "eğitilmiş Siamese v2 (dört sınıflı hasar haritası) ve baseline. Aynı görüntüde modeller arasında geçiş yapılarak "
     "zero-shot ile uyarlanmış model canlı olarak karşılaştırılabilir."],
    [("Seçenekler: ", "b"), "Öncesi görüntüye histogram eşleme açılıp kapatılabilir; böylece radyometrik "
     "normalizasyonun etkisi canlı olarak gösterilebilir. Renk yoğunluğu ayarlanabilir."],
    [("Çıktılar: ", "b"), "Sonrası görüntünün üzerine bindirilmiş renkli hasar haritası, bina alanının sınıflara göre "
     "dağılımı, çıkarım süresi ve örnek bir KATE-CD görüntüsü seçildiyse gerçek etiket ile o görüntüdeki piksel F1."],
    [("Hız: ", "b"), "512×512 bir görüntü çifti RTX 4050 Laptop GPU'da 0,1 saniyenin altında (histogram eşleme açıkken "
     "yaklaşık 0,2 saniyede) işlenir; GPU yoksa CPU'da da çalışır."],
    [("Varsayılan ayarlar: ", "b"), "Histogram eşleme, xBD modelleri seçildiğinde açık, Türkiye'ye uyarlanmış model "
     "seçildiğinde kapalı gelir; çünkü uyarlanmış model eşlemesiz eğitilmiş ve eşiği eşlemesiz seçilmiştir."],
])

# ----------------------------------------------------------------------------------- 8 tekrar üretilebilirlik
R.h1("8. Kod, Dokümantasyon ve Tekrar Üretilebilirlik")
R.p("Tüm kod, sonuç dosyaları, grafikler ve bu rapor bir GitHub deposunda düzenlenmiştir: "
    "github.com/Kerem003/deprem-hasar-tespiti. Depo yapısı:")
R.bullets([
    [("notebooks/: ", "b"), "xBD veri hazırlama ve eğitim adımlarının Kaggle notebook'ları (01–06), her birinin başında "
     "çalıştırma talimatları."],
    [("src/: ", "b"), "Ortak modüller: veri yükleme ve artırma (xbd_data.py), model, kayıp ve ölçütler (models.py), "
     "KATE-CD işlemleri (katecd.py), model ağırlıklarını yükleme (agirliklar.py)."],
    [("scripts/: ", "b"), "KATE-CD zero-shot ve ince ayar deneyleri, grafik üretimi, demo örnekleri."],
    [("results/ ve figures/: ", "b"), "Bu rapordaki tüm tablo ve grafiklerin kaynak CSV dosyaları ve görselleri."],
    [("app/: ", "b"), "Canlı demo. ", ("rapor/: ", "b"), "Bu rapor ve onu sonuç dosyalarından üreten betik. ",
     ("sunum/: ", "b"), "Proje sunumu."],
])
R.p("Tüm deneylerde sabit tohum kullanılmış (xBD: 42, KATE-CD ince ayar: 0, 1, 2), model seçimi ve eşik/kalibrasyon "
    "kararları yalnızca doğrulama bölümlerinde verilmiş, test bölümleri yalnızca raporlama için kullanılmıştır. "
    "Eğitilmiş model ağırlıkları, GitHub'ın dosya boyutu sınırı nedeniyle yarı hassasiyetli (FP16) ve parçalara "
    "bölünmüş olarak models/ klasöründedir; kod bunları yüklerken kendiliğinden birleştirir. Kullanılan başlıca "
    "kütüphaneler: PyTorch 2.14, segmentation-models-pytorch 0.6 [21], OpenCV, Hugging Face datasets ve Gradio.")

# ----------------------------------------------------------------------------------- 9 sonuç
R.h1("9. Sonuç ve Gelecek Çalışmalar")
R.p("Bu projede, afet öncesi ve sonrası uydu görüntülerinden hasar tespiti yapan bir Siamese U-Net modeli xBD veri "
    "setiyle eğitilmiş ve 2023 Kahramanmaraş depreminde test edilmiştir. Araştırma sorusunun cevabı iki parçalıdır. "
    f"Birincisi, başka ülkelerin ve afetlerin verisiyle eğitilen model Türkiye'de doğrudan işe yaramamaktadır: xBD "
    f"testinde ikili hasar F1'i {f(t_v2['bin_f1'])} olan model, Kahramanmaraş'ta ek eğitim olmadan en iyi ayarda bile "
    f"{f(zs_best['f1'])} F1 düzeyinde kalmıştır. İkincisi, bu açık az sayıda yerel etiketle hızla kapanmaktadır: "
    f"{int(n_img[0.1])} etiketli görüntüyle dört ayarın ortalama F1'i {f(low.mean())}, {int(n_img[1.0])} görüntüyle "
    f"en iyi ayarınki {f(best['f1'])} düzeyine çıkmaktadır.")
R.p("Başlıca çıkarımlar:")
R.bullets([
    [("Öncesi görüntü kritik bilgidir. ", "b"), f"Siamese mimari xBD'de skoru {ek(f(t_base['score']), 'den')} "
     f"{ek(f(t_v2['score']), 'e')} çıkarmış, Türkiye'de de yeterli yerel veriyle en iyi ayar olmuştur."],
    [("Kaynak alandaki başarı hedef alanı garanti etmez. ", "b"), "xBD'de daha iyi olan Siamese v2, Türkiye'de "
     "Siamese'den kötüdür. Hedef alandan küçük bir doğrulama kümesi, model ve eşik seçimi için gereklidir."],
    [("Radyometrik normalizasyon ucuz ve etkilidir. ", "b"), "Histogram eşleme, hiçbir eğitim gerektirmeden Siamese "
     "modellerin aktarımını iyileştirmiştir ve farklı sensörlerden gelen görüntülerde ilk adım olmalıdır."],
    [("Hızlı yerel uyarlama uygulanabilirdir. ", "b"), "Bir ince ayar, dizüstü bilgisayar GPU'sunda (RTX 4050) yaklaşık "
     f"{int(round(fs['sure_sn'].mean() / 60))} dakika sürmektedir. Bir afetten sonra onlarca görüntünün hızla "
     "etiketlenip modelin uyarlanması, sıfırdan model geliştirmeye göre çok daha gerçekçi bir iş akışıdır."],
])
R.p("Gelecek çalışmalar:")
R.bullets([
    "Türkiye depremini de içeren çok modlu BRIGHT [16] verisiyle eğitim; SAR görüntüleriyle buluttan bağımsız tespit.",
    "Etiketsiz Türkiye görüntüleriyle denetimsiz alan uyarlaması (sözde etiketleme, öz-eğitim): zero-shot ile ince ayar "
    "arasındaki farkı etiket maliyeti olmadan daraltmak.",
    "Aktif öğrenme: etiketlenecek az sayıdaki görüntüyü modelin belirsizliğine göre seçmek.",
    "Bina ayak izi verileriyle birleştirerek bina düzeyinde karar ve Türkiye için hasar derecesi etiketleri.",
    "Daha büyük kodlayıcılar ve temel model tabanlı değişim tespiti (ör. SAM-CD [15]) ile karşılaştırma.",
])

# ----------------------------------------------------------------------------------- kaynaklar
R.h1("Kaynaklar")
REFS = [
    "Gupta, R., Hosfelt, R., Sajeev, S., Patel, N., Goodman, B., Doshi, J., Heim, E., Choset, H., Gaston, M. (2019). "
    "xBD: A Dataset for Assessing Building Damage from Satellite Imagery. arXiv:1911.09296.",
    "Ronneberger, O., Fischer, P., Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. "
    "MICCAI 2015, LNCS 9351, 234–241.",
    "He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR 2016, 770–778.",
    "Daudt, R. C., Le Saux, B., Boulch, A. (2018). Fully Convolutional Siamese Networks for Change Detection. "
    "IEEE ICIP 2018, 4063–4067.",
    "Lin, T.-Y., Goyal, P., Girshick, R., He, K., Dollár, P. (2017). Focal Loss for Dense Object Detection. ICCV 2017, 2980–2988.",
    "Zheng, Z., Zhong, Y., Wang, J., Ma, A., Zhang, L. (2021). Building damage assessment for rapid disaster response "
    "with a deep object-based semantic change detection framework: From natural disasters to man-made disasters. "
    "Remote Sensing of Environment, 265, 112636.",
    "Shen, Y., Zhu, S., Yang, T., Chen, C., Pan, D., Chen, J., Xiao, L., Du, Q. (2022). BDANet: Multiscale "
    "Convolutional Neural Network With Cross-Directional Attention for Building Damage Assessment From Satellite "
    "Images. IEEE Transactions on Geoscience and Remote Sensing, 60.",
    "Weber, E., Kané, H. (2020). Building Disaster Damage Assessment in Satellite Imagery with Multi-Temporal Fusion. "
    "arXiv:2004.05525.",
    "Durnov, V. (2020). xView2 Challenge – 1st place solution. GitHub: DIUx-xView/xView2_first_place.",
    "Dong, L., Shan, J. (2013). A comprehensive review of earthquake-induced building damage detection with remote "
    "sensing techniques. ISPRS Journal of Photogrammetry and Remote Sensing, 84, 85–99.",
    "Celik, T. (2009). Unsupervised Change Detection in Satellite Images Using Principal Component Analysis and "
    "k-Means Clustering. IEEE Geoscience and Remote Sensing Letters, 6(4), 772–776.",
    "Xia, H., Wu, J., Yao, J., Zhu, H., Gong, A., Yang, J., Hu, L., Mo, F. (2023). A Deep Learning Application for "
    "Building Damage Assessment Using Ultra-High-Resolution Remote Sensing Imagery in Turkey Earthquake. "
    "International Journal of Disaster Risk Science, 14. doi:10.1007/s13753-023-00526-6.",
    "Wang, Z., Wu, C., Zhang, F., Xia, J. (2025). Constructing an Extensible Building Damage Dataset via "
    "Semi-supervised Fine-Tuning across 12 Natural Disasters. Journal of Remote Sensing. doi:10.34133/remotesensing.0733.",
    "Musaoğlu, N., Ozaydin, E., Amirgan, B., Taskin, G., Nayir, H., Kaya, H. (2025). KATE-CD: high-resolution change "
    "detection dataset from the 2023 Earthquake in Kahramanmaraş, Türkiye. Journal of Applied Remote Sensing, 19(4), "
    "044508. doi:10.1117/1.JRS.19.044508.",
    "Ding, L., Zhu, K., Peng, D., Tang, H., Yang, K., Bruzzone, L. (2024). Adapting Segment Anything Model for Change "
    "Detection in VHR Remote Sensing Images. IEEE Transactions on Geoscience and Remote Sensing, 62.",
    "Chen, H., Song, J., Dietrich, O., vd. (2025). BRIGHT: A globally distributed multimodal building damage assessment dataset "
    "with very-high-resolution for all-weather disaster response. Earth System Science Data, 17, 6217.",
    "Loshchilov, I., Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR 2019.",
    "Milletari, F., Navab, N., Ahmadi, S.-A. (2016). V-Net: Fully Convolutional Neural Networks for Volumetric Medical "
    "Image Segmentation. 3DV 2016, 565–571.",
    "Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., Fei-Fei, L. (2009). ImageNet: A Large-Scale Hierarchical Image "
    "Database. CVPR 2009, 248–255.",
    "Abid, A., Abdalla, A., Abid, A., Khan, D., Alfozan, A., Zou, J. (2019). Gradio: Hassle-Free Sharing and Testing "
    "of ML Models in the Wild. arXiv:1906.02569.",
    "Iakubovskii, P. (2019). Segmentation Models Pytorch. GitHub: qubvel/segmentation_models.pytorch.",
]
for i, ref in enumerate(REFS, 1):
    R.p(f"[{i}] {ref}", size=9.5, after=3, align="left")

cp = R.doc.core_properties
cp.author = ", ".join(ad for ad, _, _ in EKIP)
cp.title = "Uydu Görüntülerinden Deprem Hasar Tespiti"
cp.comments = ""
R.save(OUT)
print("kaydedildi:", OUT)
