"""Rapor grafikleri (KATE-CD bölümü): zero-shot karşılaştırması, ince ayar eğrisi, nitel örnekler.

Kullanım: python scripts/grafikleri_uret.py
Girdi : results/katecd/zero_shot.csv, results/katecd/ince_ayar.csv, models/
Çıktı : figures/katecd_*.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
RES = os.path.join(ROOT, "results", "katecd")
FIG = os.path.join(ROOT, "figures")
CACHE = os.environ.get("KATECD_CACHE", os.path.join(ROOT, "data", "katecd"))

# Sabit sıralı kategorik palet (renk sıraya göre değil, varlığa göre atanır)
C = {"siamese|xbd": "#257de0", "siamese|imagenet": "#f47230", "post|xbd": "#00b894", "post|imagenet": "#f2a600"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
                     "axes.spines.top": False, "axes.spines.right": False})
from matplotlib.ticker import FuncFormatter  # noqa: E402
VIRGUL = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def tr(v, n=2):
    return f"{v:.{n}f}".replace(".", ",")


LABEL = {"siamese|xbd": "Siamese · xBD ön eğitimli", "siamese|imagenet": "Siamese · sadece ImageNet",
         "post|xbd": "Sadece sonrası · xBD ön eğitimli", "post|imagenet": "Sadece sonrası · sadece ImageNet"}


def fig_zero_shot():
    df = pd.read_csv(os.path.join(RES, "zero_shot.csv"))
    names = {"baseline": "Baseline (sonrası)", "siamese": "Siamese", "siamese_v2": "Siamese v2"}
    df["etiket"] = df["model"].map(names) + "  ·  " + df["ayar"].str.replace("0.50", "0,50", regex=False)
    df = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(df) + 1.0))
    ax.barh(df["etiket"], df["f1"], color="#257de0", height=0.6)
    for y, v in enumerate(df["f1"]):
        ax.text(v + 0.005, y, tr(v), va="center", fontsize=9, color=TEXT)
    ax.set_xlabel("Piksel F1 (hasarlı sınıf, KATE-CD test)")
    ax.xaxis.set_major_formatter(VIRGUL)
    ax.set_xlim(0, max(0.4, df["f1"].max() + 0.06))
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    ax.set_title("Zero-shot: xBD ile eğitilen modeller Kahramanmaraş'ta", loc="left", color=TEXT)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "katecd_zero_shot.png"), dpi=150); plt.close()


def fig_few_shot():
    p = os.path.join(RES, "ince_ayar.csv")
    if not os.path.exists(p):
        print("ince_ayar.csv yok, ince ayar grafiği atlandı"); return
    df = pd.read_csv(p)
    zs = pd.read_csv(os.path.join(RES, "zero_shot.csv"))
    best_zs = zs.loc[zs["f1"].idxmax()]
    g = df.groupby(["model", "baslangic", "oran"]).agg(f1=("f1", "mean"), sd=("f1", "std"), n=("f1", "size"),
                                                         goruntu=("goruntu", "first")).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    markers = {"siamese|xbd": "o", "siamese|imagenet": "s", "post|xbd": "^", "post|imagenet": "D"}
    ends = []  # (y, x, metin) — uç etiketleri çakışmasın diye sonra yerleştirilir
    for key in C:
        mode, init = key.split("|")
        s = g[(g["model"] == mode) & (g["baslangic"] == init)].sort_values("oran")
        if s.empty:
            continue
        x = s["goruntu"].to_numpy()
        ax.plot(x, s["f1"], color=C[key], lw=2, marker=markers[key], ms=7, label=LABEL[key])
        if (s["n"] > 1).any():
            ax.fill_between(x, s["f1"] - s["sd"].fillna(0), s["f1"] + s["sd"].fillna(0), color=C[key], alpha=0.12, lw=0)
        ends.append([float(s["f1"].iloc[-1]), x[-1], tr(s["f1"].iloc[-1])])
    ends.sort(key=lambda e: e[0])
    yl = [e[0] for e in ends]
    for i in range(1, len(yl)):  # en az 0,022 aralık
        yl[i] = max(yl[i], yl[i - 1] + 0.022)
    for (yv, xv, txt), yt in zip(ends, yl):
        ax.annotate(txt, (xv, yv), xytext=(xv * 1.06, yt), textcoords="data", va="center", fontsize=9, color=TEXT)
    ax.axhline(best_zs["f1"], color="#888888", ls="--", lw=1.5)
    ax.text(g["goruntu"].min(), best_zs["f1"] + 0.012,
            f"En iyi zero-shot (Türkiye verisi yok): {tr(best_zs['f1'])}", color=TEXT2, fontsize=9)
    ax.set_xscale("log")
    xt = sorted(g["goruntu"].unique())
    ax.set_xticks(xt); ax.set_xticklabels([str(v) for v in xt]); ax.minorticks_off()
    ax.set_xlabel("İnce ayarda kullanılan KATE-CD eğitim görüntüsü (log ölçek)")
    ax.set_ylabel("Piksel F1 (KATE-CD test)")
    ax.yaxis.set_major_formatter(VIRGUL)
    ax.set_ylim(0.2, 0.75)
    ax.set_xlim(xt[0] / 1.15, xt[-1] * 1.25)
    ax.grid(color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    ax.set_title("Az etiketle uyarlama: ortalama ± std (3 tohum)", loc="left", color=TEXT)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "katecd_ince_ayar.png"), dpi=150); plt.close()


def fig_curves():
    p = os.path.join(RES, "ince_ayar_egriler.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    df = df[np.isclose(df["oran"], 1.0)]
    fig, ax = plt.subplots(figsize=(8, 4))
    for key in C:
        mode, init = key.split("|")
        s = df[(df["model"] == mode) & (df["baslangic"] == init)].groupby("adim")["val_f1"].mean()
        if len(s):
            ax.plot(s.index, s.values, color=C[key], lw=2, marker="o", ms=5, label=LABEL[key])
    ax.set_xlabel("Eğitim adımı (batch = 4)"); ax.set_ylabel("Doğrulama piksel F1")
    ax.yaxis.set_major_formatter(VIRGUL)
    ax.set_ylim(0.2, 0.65); ax.grid(color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("KATE-CD ince ayar öğrenme eğrileri (%100 veri, tohum ortalaması)", loc="left", color=TEXT)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "katecd_ogrenme_egrileri.png"), dpi=150); plt.close()


def fig_qualitative():
    from agirliklar import agirlik_var, agirlik_yukle
    from models import DamageUNet
    from katecd import load_katecd, predict_damage_prob
    if not agirlik_var("siamese_v2_katecd.pth"):
        print("ince ayarlı model yok, nitel grafik atlandı"); return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    te = load_katecd(CACHE)["test"]
    zs = pd.read_csv(os.path.join(RES, "zero_shot.csv"))
    r = zs[(zs["model"] == "siamese_v2") & (zs["ayar"] == "eşik + hist")].iloc[0]
    thr_ft = float(pd.read_csv(os.path.join(RES, "demo_modeli.csv"))["esik"].iloc[0])

    def load(fname):
        m = DamageUNet(mode="siamese", encoder_weights=None).to(dev)
        m.load_state_dict(agirlik_yukle(fname, dev))
        return m.eval()

    ratio = te["y"].reshape(len(te["y"]), -1).mean(1)
    order = np.argsort(-ratio)
    idx = [order[0], order[3], order[len(order) // 2], order[-4]]
    pre, post, y = te["pre"][idx], te["post"][idx], te["y"][idx].astype(bool)
    p_zs = predict_damage_prob(load("siamese_v2.pth"), "siamese", pre, post, dev, hist_match=True) >= r["esik"]
    p_ft = predict_damage_prob(load("siamese_v2_katecd.pth"), "siamese", pre, post, dev) >= thr_ft

    def ov(img, m, col):
        o = img.copy()
        o[m] = (0.45 * o[m] + 0.55 * np.array(col)).astype(np.uint8)
        return o

    fig, axes = plt.subplots(len(idx), 5, figsize=(17, 3.5 * len(idx)))
    titles = ["Öncesi", "Sonrası", "Gerçek hasar (KATE-CD)", "Zero-shot (Siamese v2 + hist. eşleme)", "İnce ayar sonrası (Siamese v2 + KATE-CD)"]
    for i in range(len(idx)):
        panels = [pre[i], post[i], ov(post[i], y[i], (230, 0, 0)), ov(post[i], p_zs[i], (230, 0, 0)), ov(post[i], p_ft[i], (230, 0, 0))]
        for j, im in enumerate(panels):
            axes[i, j].imshow(im); axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(titles[j], fontsize=11)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "katecd_nitel_karsilastirma.png"), dpi=80); plt.close()


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig_zero_shot()
    fig_few_shot()
    fig_curves()
    fig_qualitative()
    print("grafikler:", sorted(f for f in os.listdir(FIG) if f.startswith("katecd_")))
