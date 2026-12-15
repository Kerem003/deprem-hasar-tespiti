"""Siamese U-Net mimari şeması (rapor için). Kullanım: python scripts/mimari_semasi.py -> figures/mimari_siamese_unet.png"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT, TEXT2 = "#191919", "#555555"
BLUE, ORANGE, AQUA, GRAY = "#cce3fd", "#fde0cf", "#c8f0e6", "#efefef"

fig, ax = plt.subplots(figsize=(13, 6.2))
ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis("off")


def box(x, y, w, h, text, fc, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="#8a8a8a", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=TEXT,
            fontweight="bold" if bold else "normal")


def arrow(x1, y1, x2, y2, color="#666666"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2))


box(0.1, 4.4, 1.5, 1.0, "Öncesi görüntü\n512×512×3", GRAY)
box(0.1, 0.8, 1.5, 1.0, "Sonrası görüntü\n512×512×3", GRAY)

chans = [64, 64, 128, 256, 512]
scale = ["1/2", "1/4", "1/8", "1/16", "1/32"]
xs = [2.1 + i * 1.05 for i in range(5)]
for i, (x, c, s) in enumerate(zip(xs, chans, scale)):
    box(x, 4.4, 0.9, 1.0, f"E{i + 1}\n{c} kanal\n{s}", BLUE, fs=8)
    box(x, 0.8, 0.9, 1.0, f"E{i + 1}\n{c} kanal\n{s}", BLUE, fs=8)
    box(x, 2.6, 0.9, 1.0, f"F{i + 1}\n[ö, s, |s−ö|]\n1×1 conv", ORANGE, fs=7.5)
    arrow(x + 0.45, 4.4, x + 0.45, 3.62)
    arrow(x + 0.45, 1.8, x + 0.45, 2.58)
    if i:
        arrow(xs[i - 1] + 0.9, 4.9, x, 4.9); arrow(xs[i - 1] + 0.9, 1.3, x, 1.3)
arrow(1.6, 4.9, xs[0], 4.9); arrow(1.6, 1.3, xs[0], 1.3)
ax.text(4.2, 5.65, "ResNet-34 kodlayıcı (ortak ağırlıklar, ImageNet → lokalizasyon U-Net ile ön eğitimli)",
        ha="center", fontsize=9, color=TEXT2)
ax.plot([2.0, 7.1], [3.1, 3.1], alpha=0)
ax.annotate("", xy=(2.05, 1.95), xytext=(2.05, 4.25), arrowprops=dict(arrowstyle="<->", color="#999999", lw=1, ls="--"))
ax.text(1.95, 3.1, "ağırlık\npaylaşımı", ha="right", va="center", fontsize=8, color=TEXT2)

box(7.6, 2.45, 2.2, 1.3, "U-Net kod çözücü\n5 blok (256→16 kanal)\nüst örnekleme + atlama\nbağlantıları F4…F1", AQUA, fs=8.5)
arrow(xs[-1] + 0.9, 3.1, 7.6, 3.1)
box(10.3, 2.45, 2.5, 1.3, "Hasar haritası\n512×512×5\narka plan · hasarsız · az\nağır · yıkılmış", GRAY, fs=8.5)
arrow(9.8, 3.1, 10.3, 3.1)
ax.text(11.55, 1.95, "KATE-CD uyarlaması:\nP(hasarlı) = P(az)+P(ağır)+P(yıkılmış)", ha="center", fontsize=8.5, color=TEXT2)
ax.text(6.5, 0.2, "Kayıp: ağırlıklı focal (γ=1) + Dice  ·  AdamW, kosinüs öğrenme oranı  ·  karışık hassasiyet (FP16)",
        ha="center", fontsize=9, color=TEXT2)
plt.tight_layout()
plt.savefig(os.path.join(ROOT, "figures", "mimari_siamese_unet.png"), dpi=150)
print("figures/mimari_siamese_unet.png")
