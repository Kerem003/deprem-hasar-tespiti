"""KATE-CD (Kahramanmaraş 2023) üzerinde zero-shot değerlendirme.

xBD ile eğitilmiş modeller (Türkiye verisi hiç görmeden) KATE-CD test bölümünde ölçülür.
Karşılaştırılan çıkarım ayarları:
  - argmax            : eğitimdeki karar kuralı (hasarlı sınıflardan biri en olası ise hasarlı)
  - eşik              : hasar olasılığı > t; t sadece KATE-CD *validation* bölümünde seçilir
  - eşik + hist       : öncesi görüntü sonrasının renk dağılımına eşlenir (radyometrik normalizasyon)
  - eşik + hist + TTA : ek olarak yatay/dikey çevirmeyle test zamanı artırma

Kullanım:  python scripts/katecd_zero_shot.py
Çıktı   :  results/katecd/zero_shot.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from agirliklar import agirlik_yukle  # noqa: E402
from models import DamageUNet  # noqa: E402
from katecd import load_katecd, predict_damage_prob, pixel_metrics, region_metrics, best_threshold  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE = os.environ.get("KATECD_CACHE", os.path.join(ROOT, "data", "katecd"))
OUT = os.path.join(ROOT, "results", "katecd")
MODELS = [("baseline", "post", "baseline.pth"), ("siamese", "siamese", "siamese.pth"), ("siamese_v2", "siamese", "siamese_v2.pth")]
SETTINGS = [("eşik", False, False), ("eşik + hist", True, False), ("eşik + hist + TTA", True, True)]


def load(mode, fname):
    m = DamageUNet(mode=mode, encoder_weights=None).to(DEVICE)
    m.load_state_dict(agirlik_yukle(fname, DEVICE))
    return m.eval()


def main():
    os.makedirs(OUT, exist_ok=True)
    data = load_katecd(CACHE)
    va, te = data["validation"], data["test"]
    print({k: len(v["y"]) for k, v in data.items()}, "| cihaz:", DEVICE)
    rows = []
    for name, mode, fname in MODELS:
        model = load(mode, fname)
        t0 = time.time()
        # argmax kuralı = olasılık > 0.5 (ikili hasar olasılığı, hasarlı sınıfların toplamı)
        p_te = predict_damage_prob(model, mode, te["pre"], te["post"], DEVICE)
        rows.append({"model": name, "ayar": "argmax (0.50)", "esik": 0.5,
                     **pixel_metrics(p_te, te["y"], 0.5), **region_metrics(p_te, te["y"], 0.5)})
        for label, hm, tta in SETTINGS:
            if mode == "post" and hm:
                continue  # baseline öncesi görüntüyü kullanmıyor, histogram eşleme anlamsız
            p_va = predict_damage_prob(model, mode, va["pre"], va["post"], DEVICE, hist_match=hm, tta=tta)
            thr, _ = best_threshold(p_va, va["y"])
            p_te = predict_damage_prob(model, mode, te["pre"], te["post"], DEVICE, hist_match=hm, tta=tta)
            rows.append({"model": name, "ayar": label, "esik": thr,
                         **pixel_metrics(p_te, te["y"], thr), **region_metrics(p_te, te["y"], thr)})
        if mode == "post":   # baseline için TTA ayrıca
            p_va = predict_damage_prob(model, mode, va["pre"], va["post"], DEVICE, tta=True)
            thr, _ = best_threshold(p_va, va["y"])
            p_te = predict_damage_prob(model, mode, te["pre"], te["post"], DEVICE, tta=True)
            rows.append({"model": name, "ayar": "eşik + TTA", "esik": thr,
                         **pixel_metrics(p_te, te["y"], thr), **region_metrics(p_te, te["y"], thr)})
        print(f"{name}: {time.time() - t0:.0f} sn")
        del model
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "zero_shot.csv"), index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
