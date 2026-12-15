"""KATE-CD test bölümünde hata analizi: zero-shot ve ince ayarlı modelin hatalarının nereden geldiği.

Her model için:
  - yanlış pozitif (FP) piksellerin ne kadarı gerçek hasar bölgesinin hemen kenarında (<= SINIR px), ne kadarı
    uzakta (gerçek yanlış alarm)
  - yanlış negatif (FN) piksellerin ne kadarı hiç bulunamayan bölgelerden, ne kadarı kısmen bulunan bölgelerden
  - hasar oranına göre gruplanmış (küçük / orta / büyük hasar) birleşik piksel F1

Kullanım: python scripts/katecd_hata_analizi.py
Çıktı   : results/katecd/hata_analizi.csv, results/katecd/hata_analizi_gruplar.csv, results/katecd/goruntu_bazinda.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from agirliklar import agirlik_yukle  # noqa: E402
from models import DamageUNet  # noqa: E402
from katecd import load_katecd, predict_damage_prob  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE = os.environ.get("KATECD_CACHE", os.path.join(ROOT, "data", "katecd"))
RES = os.path.join(ROOT, "results", "katecd")
SINIR = 10          # piksel (~3-5 m): bu mesafedeki FP'ler "sınır hatası" sayılır
GRUPLAR = [(0, 0.02, "küçük (<%2)"), (0.02, 0.05, "orta (%2-5)"), (0.05, 1.01, "büyük (>%5)")]


def load(fname):
    m = DamageUNet(mode="siamese", encoder_weights=None).to(DEVICE)
    m.load_state_dict(agirlik_yukle(fname, DEVICE))
    return m.eval()


def main():
    te = load_katecd(CACHE)["test"]
    zs = pd.read_csv(os.path.join(RES, "zero_shot.csv"))
    thr = lambda m: float(zs[(zs["model"] == m) & (zs["ayar"] == "eşik + hist")]["esik"].iloc[0])  # noqa: E731
    thr_ft = float(pd.read_csv(os.path.join(RES, "demo_modeli.csv"))["esik"].iloc[0])
    runs = [("Zero-shot Siamese + hist", "siamese.pth", True, thr("siamese")),
            ("Zero-shot Siamese v2 + hist", "siamese_v2.pth", True, thr("siamese_v2")),
            ("İnce ayarlı (Siamese v2 + KATE-CD)", "siamese_v2_katecd.pth", False, thr_ft)]
    y = te["y"].astype(bool)
    ratio = y.reshape(len(y), -1).mean(1)
    near = np.stack([ndimage.binary_dilation(t, iterations=SINIR) & ~t for t in y])
    per_img, summary, groups = [], [], []
    for name, fname, hist, t in runs:
        pred = predict_damage_prob(load(fname), "siamese", te["pre"], te["post"], DEVICE, hist_match=hist) >= t
        tp = (pred & y).sum((1, 2)); fp = (pred & ~y).sum((1, 2)); fn = (~pred & y).sum((1, 2))
        fp_near = (pred & near).sum((1, 2))
        fn_missed = 0
        for p, g in zip(pred, y):
            lab, n = ndimage.label(g)
            if n:
                hit = ndimage.sum(p, lab, index=np.arange(1, n + 1)) > 0
                fn_missed += int(np.isin(lab, np.arange(1, n + 1)[~hit]).sum())
        for i in range(len(y)):
            per_img.append({"model": name, "goruntu": i, "hasar_orani": ratio[i], "tahmin_orani": pred[i].mean(),
                            "f1": 2 * tp[i] / max(2 * tp[i] + fp[i] + fn[i], 1)})
        TP, FP, FN = tp.sum(), fp.sum(), fn.sum()
        summary.append({"model": name, "esik": t, "f1": 2 * TP / (2 * TP + FP + FN),
                        "fp_sinir_payi": fp_near.sum() / max(FP, 1),
                        "fn_hic_bulunmayan_payi": fn_missed / max(FN, 1),
                        "f1_sinir_haric": 2 * TP / (2 * TP + FP - fp_near.sum() + FN),
                        "goruntu_f1_medyan": float(np.median(2 * tp / np.maximum(2 * tp + fp + fn, 1)))})
        for lo, hi, lab in GRUPLAR:
            s = (ratio >= lo) & (ratio < hi)
            groups.append({"model": name, "grup": lab, "goruntu": int(s.sum()),
                           "f1": 2 * tp[s].sum() / max(2 * tp[s].sum() + fp[s].sum() + fn[s].sum(), 1)})
        print(summary[-1])
    pd.DataFrame(summary).to_csv(os.path.join(RES, "hata_analizi.csv"), index=False)
    pd.DataFrame(groups).to_csv(os.path.join(RES, "hata_analizi_gruplar.csv"), index=False)
    pd.DataFrame(per_img).to_csv(os.path.join(RES, "goruntu_bazinda.csv"), index=False)
    print(pd.DataFrame(groups).pivot(index="grup", columns="model", values="f1").round(3))


if __name__ == "__main__":
    main()
