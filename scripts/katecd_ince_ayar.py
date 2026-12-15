"""KATE-CD ile az etiketle ince ayar (few-shot) deneyi.

Soru: xBD ile ön eğitim, Türkiye'de az sayıda etiketli görüntüyle uyarlamada ne kazandırıyor?

Her deney için:
  - mimari     : siamese (öncesi + sonrası) ya da post (sadece sonrası)
  - başlangıç  : xbd (Adım 6/7'de xBD ile eğitilmiş ağırlıklar) ya da imagenet (sadece ImageNet kodlayıcı)
  - veri oranı : KATE-CD train bölümünün %10 / %25 / %100'ü
  - tohum      : farklı rastgele alt küme + başlangıç

Model 5 sınıflı çıktısını koruyor; ikili etiketle eğitmek için "hasarlı" logit'i
log P(az+ağır+yıkılmış) - log P(arka plan+hasarsız) kullanılıyor (BCE + Dice).
Böylece aynı model hem xBD sınıflarını hem Türkiye uyarlamasını taşıyor ve demo aynı kalıyor.

Eşik KATE-CD validation bölümünde seçilir, test bölümüne olduğu gibi uygulanır.

Kullanım:
  python scripts/katecd_ince_ayar.py                     # tüm deney ızgarası
  python scripts/katecd_ince_ayar.py --hizli             # tek deney, kısa (kontrol için)
  python scripts/katecd_ince_ayar.py --kaydet-en-iyi     # siamese/xbd/%100 modelini models/ altına kaydeder
Çıktı: results/katecd/ince_ayar.csv (her satır bir deney), results/katecd/ince_ayar_egriler.csv
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from agirliklar import agirlik_yukle  # noqa: E402
from models import DamageUNet  # noqa: E402
from katecd import (load_katecd, predict_damage_prob, pixel_metrics, region_metrics,  # noqa: E402
                    best_threshold, damage_logit, gpu_norm)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE = os.environ.get("KATECD_CACHE", os.path.join(ROOT, "data", "katecd"))
OUT = os.path.join(ROOT, "results", "katecd")
XBD_W = {"siamese": "siamese_v2.pth", "post": "baseline.pth"}

STEPS = 1200          # her deneyde aynı sayıda güncelleme (veri oranından bağımsız, adil karşılaştırma)
BATCH = 4
CROP = 384            # 512x512 görüntüden rastgele kırpma (veri artırma + bellek)
LR = {"xbd": 1e-4, "imagenet": 3e-4}
EVAL_EVERY = 200


def batch_iter(d, idx, rng):
    """Rastgele kırpma CPU'da (sadece dilimleme), geri kalan artırma GPU'da.

    Geometrik artırma (çevirme, 90° döndürme) öncesi, sonrası ve etikete aynı;
    renk artırması (kontrast, parlaklık) öncesi ve sonrasına ayrı ayrı, çünkü iki görüntü farklı uydu/tarihten.
    """
    H = d["pre"].shape[1]
    while True:
        sel = rng.choice(idx, BATCH, replace=len(idx) < BATCH)
        ij = rng.integers(0, H - CROP + 1, (BATCH, 2))
        crop = lambda a: np.stack([a[k, i:i + CROP, j:j + CROP] for k, (i, j) in zip(sel, ij)])  # noqa: E731
        x = torch.from_numpy(np.concatenate([crop(d["pre"]), crop(d["post"])], -1)).to(DEVICE)   # B×H×W×6
        y = torch.from_numpy(crop(d["y"])).to(DEVICE)
        x = x.permute(0, 3, 1, 2).float()                                                        # B×6×H×W
        y = y[:, None].float()
        out_x, out_y = [], []
        for b in range(BATCH):
            xb, yb = x[b], y[b]
            if rng.random() < 0.5:
                xb, yb = xb.flip(-1), yb.flip(-1)
            if rng.random() < 0.5:
                xb, yb = xb.flip(-2), yb.flip(-2)
            k = int(rng.integers(4))
            xb, yb = torch.rot90(xb, k, (-2, -1)), torch.rot90(yb, k, (-2, -1))
            for s in (slice(0, 3), slice(3, 6)):
                if rng.random() < 0.8:
                    xb[s] = (xb[s] * rng.uniform(0.75, 1.25) + rng.uniform(-25, 25)).clamp(0, 255)
            out_x.append(xb); out_y.append(yb)
        x = torch.stack(out_x).permute(0, 2, 3, 1)                                               # B×H×W×6
        yield gpu_norm(x[..., :3], DEVICE), gpu_norm(x[..., 3:], DEVICE), torch.stack(out_y)[:, 0]


def loss_fn(logits, y, pos_weight):
    z = damage_logit(logits)
    bce = F.binary_cross_entropy_with_logits(z, y, pos_weight=pos_weight)
    p = torch.sigmoid(z)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return bce + dice


def build(mode, init):
    if init == "xbd":
        m = DamageUNet(mode=mode, encoder_weights=None)
        m.load_state_dict(agirlik_yukle(XBD_W[mode]))
    else:
        m = DamageUNet(mode=mode, encoder_weights="imagenet")
    return m.to(DEVICE)


def run(data, mode, init, frac, seed, steps=STEPS, log_curve=None):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    tr, va, te = data["train"], data["validation"], data["test"]
    n = len(tr["y"])
    idx = np.sort(rng.permutation(n)[:max(4, int(round(frac * n)))])
    model = build(mode, init)
    pos = tr["y"][idx].mean()
    pos_weight = torch.tensor(min(10.0, (1 - pos) / max(pos, 1e-6)) ** 0.5, device=DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR[init], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    it = batch_iter(tr, idx, rng)
    warm = 50
    best = (-1, None, None)   # (val f1, state, step)
    t0 = time.time()
    for step in range(1, steps + 1):
        lr = LR[init] * (step / warm if step <= warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / (steps - warm))))
        for g in opt.param_groups:
            g["lr"] = lr
        pre, post, y = next(it)
        model.train()
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            logits = model(pre if mode == "siamese" else None, post)
        loss = loss_fn(logits.float(), y, pos_weight)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if step % EVAL_EVERY == 0 or step == steps:
            p_va = predict_damage_prob(model, mode, va["pre"], va["post"], DEVICE)
            thr, f1 = best_threshold(p_va, va["y"])
            if log_curve is not None:
                log_curve.append({"model": mode, "baslangic": init, "oran": frac, "tohum": seed, "adim": step,
                                  "kayip": float(loss.item()), "val_f1": f1, "val_esik": thr})
            if f1 > best[0]:
                best = (f1, {k: v.detach().clone() for k, v in model.state_dict().items()}, step)
    model.load_state_dict(best[1])
    p_va = predict_damage_prob(model, mode, va["pre"], va["post"], DEVICE)
    thr, vf1 = best_threshold(p_va, va["y"])
    p_te = predict_damage_prob(model, mode, te["pre"], te["post"], DEVICE)
    res = {"model": mode, "baslangic": init, "oran": frac, "goruntu": len(idx), "tohum": seed,
           "en_iyi_adim": best[2], "val_f1": vf1, "esik": thr,
           **pixel_metrics(p_te, te["y"], thr), **region_metrics(p_te, te["y"], thr), "sure_sn": round(time.time() - t0)}
    return res, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hizli", action="store_true")
    ap.add_argument("--kaydet-en-iyi", action="store_true")
    ap.add_argument("--tohumlar", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--oranlar", type=float, nargs="+", default=[0.1, 0.25, 1.0])
    ap.add_argument("--modeller", nargs="+", default=["siamese", "post"])
    ap.add_argument("--baslangiclar", nargs="+", default=["xbd", "imagenet"])
    ap.add_argument("--cikti", default="ince_ayar.csv")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    data = load_katecd(CACHE)

    if a.kaydet_en_iyi:
        res, model = run(data, "siamese", "xbd", 1.0, 0)
        print(res)
        torch.save(model.state_dict(), os.path.join(ROOT, "models", "siamese_v2_katecd.pth"))
        pd.DataFrame([res]).to_csv(os.path.join(OUT, "demo_modeli.csv"), index=False)
        return

    if a.hizli:
        res, _ = run(data, "siamese", "xbd", 0.1, 0, steps=200)
        print(res)
        return

    out_path = os.path.join(OUT, a.cikti)
    curve_path = os.path.join(OUT, a.cikti.replace(".csv", "_egriler.csv"))
    done = pd.read_csv(out_path) if os.path.exists(out_path) else pd.DataFrame()
    curves = pd.read_csv(curve_path).to_dict("records") if os.path.exists(curve_path) else []
    rows = done.to_dict("records")
    for seed in a.tohumlar:
        for frac in a.oranlar:
            for mode in a.modeller:
                for init in a.baslangiclar:
                    if len(done) and ((done["model"] == mode) & (done["baslangic"] == init) &
                                      (np.isclose(done["oran"], frac)) & (done["tohum"] == seed)).any():
                        continue   # yarıda kalan çalıştırmayı kaldığı yerden sürdür
                    res, model = run(data, mode, init, frac, seed, log_curve=curves)
                    del model; torch.cuda.empty_cache()
                    rows.append(res)
                    pd.DataFrame(rows).to_csv(out_path, index=False)
                    pd.DataFrame(curves).to_csv(curve_path, index=False)
                    print(f"{mode:8s} {init:9s} %{int(frac * 100):3d} tohum {seed} | val F1 {res['val_f1']:.3f} | "
                          f"test F1 {res['f1']:.3f} (P {res['precision']:.3f} R {res['recall']:.3f}) | "
                          f"bölge F1 {res['bolge_f1']:.3f} | {res['sure_sn']} sn", flush=True)


if __name__ == "__main__":
    main()
