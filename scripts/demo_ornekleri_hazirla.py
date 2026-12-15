"""Demo için KATE-CD test bölümünden örnek çiftleri (öncesi, sonrası, gerçek etiket) app/ornekler/ altına yazar.

Hasar oranı farklı (yüksek, orta, düşük) örnekler seçilir ki demo sadece kolay örnekleri göstermesin.
Kullanım: python scripts/demo_ornekleri_hazirla.py
"""
import glob
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from katecd import load_katecd  # noqa: E402

CACHE = os.environ.get("KATECD_CACHE", os.path.join(ROOT, "data", "katecd"))
OUT = os.path.join(ROOT, "app", "ornekler")

te = load_katecd(CACHE)["test"]
ratio = te["y"].reshape(len(te["y"]), -1).mean(1)
order = np.argsort(-ratio)
pick = [order[0], order[2], order[len(order) // 3], order[len(order) // 2], order[-3]]

os.makedirs(OUT, exist_ok=True)
for f in glob.glob(os.path.join(OUT, "*.png")):
    os.remove(f)
for k, i in enumerate(pick):
    Image.fromarray(te["pre"][i]).save(os.path.join(OUT, f"kahramanmaras_{k}_oncesi.png"))
    Image.fromarray(te["post"][i]).save(os.path.join(OUT, f"kahramanmaras_{k}_sonrasi.png"))
    Image.fromarray(te["y"][i] * 255).save(os.path.join(OUT, f"kahramanmaras_{k}_etiket.png"))
    print(f"örnek {k}: test #{i}, hasarlı piksel %{100 * ratio[i]:.1f}")
