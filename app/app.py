"""Canlı demo: uydu görüntüsünden deprem hasar tespiti (Gradio, yerel çalışır, internet gerekmez).

Çalıştırma (repo kök klasöründen):
    python app/app.py
Tarayıcıda http://127.0.0.1:7860 adresi açılır.

Arayüz:
  - Afet öncesi ve sonrası görüntüyü yükle ya da alttaki Kahramanmaraş örneklerinden birine tıkla.
  - Model seç: xBD modeli (4 hasar sınıfı) ya da Türkiye'ye uyarlanmış model (KATE-CD ile ince ayar).
  - Çıktı: renkli hasar haritası + hasar oranları. Örnek seçildiyse gerçek etiket (KATE-CD) de gösterilir.
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from agirliklar import agirlik_var, agirlik_yukle  # noqa: E402
from models import DamageUNet  # noqa: E402
from xbd_data import to_tensor  # noqa: E402
from katecd import damage_logit, match_histogram  # noqa: E402

import gradio as gr  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DIR = os.path.join(ROOT, "models")
EX_DIR = os.path.join(ROOT, "app", "ornekler")
PALETTE = np.array([[0, 0, 0], [0, 200, 0], [255, 230, 0], [255, 130, 0], [230, 0, 0]], dtype=np.uint8)
NAMES = ["Hasarsız", "Az hasarlı", "Ağır hasarlı", "Yıkılmış"]
MAX_SIDE = 1024

# (görünen ad, dosya, mod, tür)
CANDIDATES = [
    ("Siamese – Türkiye'ye uyarlanmış (KATE-CD ince ayar)", "siamese_v2_katecd.pth", "siamese", "ikili"),
    ("Siamese v2 – sadece xBD (4 hasar sınıfı)", "siamese_v2.pth", "siamese", "xbd"),
    ("Baseline – sadece sonrası görüntü (xBD)", "baseline.pth", "post", "xbd"),
]


def _threshold(fname, default=0.5):
    """İnce ayarlı model için doğrulamada seçilen eşik (results/katecd/demo_modeli.csv)."""
    p = os.path.join(ROOT, "results", "katecd", "demo_modeli.csv")
    if fname.endswith("_katecd.pth") and os.path.exists(p):
        import pandas as pd
        return float(pd.read_csv(p)["esik"].iloc[0])
    return default


def _bias(fname):
    """xBD modelleri için doğrulamada bulunan sınıf kaydırmaları (results/xbd/sinif_kaydirma.json, Adım 7)."""
    import json
    p = os.path.join(ROOT, "results", "xbd", "sinif_kaydirma.json")
    key = {"siamese_v2.pth": "siamese_v2", "siamese.pth": "siamese", "baseline.pth": "baseline"}.get(fname)
    if key and os.path.exists(p):
        return torch.tensor(json.load(open(p))[key], dtype=torch.float32, device=DEVICE)
    return None


def apply_bias(logits, bias):
    """Hasar sınıflarının logit'lerine kaydırma ekler; bina var/yok kararını değiştirmez."""
    if bias is None:
        return logits
    loc = logits.argmax(1, keepdim=True) > 0
    adj = logits.clone()
    adj[:, 1:] += bias.view(1, -1, 1, 1)
    adj[:, :1] = torch.where(loc, torch.full_like(adj[:, :1], -1e4), torch.full_like(adj[:, :1], 1e4))
    return adj


MODELS, BIASES = {}, {}
for label, fname, mode, kind in CANDIDATES:
    if agirlik_var(fname):
        m = DamageUNet(mode=mode, encoder_weights=None).to(DEVICE)
        m.load_state_dict(agirlik_yukle(fname, DEVICE))
        MODELS[label] = (m.eval(), mode, kind, _threshold(fname))
        BIASES[label] = _bias(fname)
if not MODELS:
    raise SystemExit(f"{MODEL_DIR} içinde model bulunamadı. README'deki 'Model ağırlıkları' bölümüne bakın.")
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
    _x = torch.zeros(1, 3, 512, 512, device=DEVICE)     # ısınma: canlı demoda ilk tıklama yavaş olmasın
    for _m, _mode, _, _ in MODELS.values():
        _m(_x if _mode == "siamese" else None, _x)


def rgb(a):
    a = np.asarray(a)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    return np.ascontiguousarray(a[..., :3]).astype(np.uint8)


def fit(img):
    img = rgb(img)
    h, w = img.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    if s < 1:
        img = np.array(Image.fromarray(img).resize((int(w * s), int(h * s)), Image.BILINEAR))
    return img


@torch.no_grad()
def predict(label, pre, post, hist):
    model, mode, kind, thr = MODELS[label]
    if hist and mode == "siamese":
        pre = match_histogram(pre, post)
    H, W = post.shape[:2]
    ph, pw = (-H) % 32, (-W) % 32

    def prep(img):
        t = to_tensor(img)[None].to(DEVICE)
        return F.pad(t, (0, pw, 0, ph), mode="reflect") if (ph or pw) else t

    with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
        lg = model(prep(pre) if mode == "siamese" else None, prep(post)).float()[:, :, :H, :W]
    if kind == "ikili":
        p = torch.sigmoid(damage_logit(lg))[0].cpu().numpy()
        return (p >= thr).astype(np.uint8) * 4, p     # hasarlı alanı kırmızı göster
    cls = apply_bias(lg, BIASES[label]).argmax(1)[0].cpu().numpy().astype(np.uint8)
    return cls, None


def tr(v, n=1):
    return f"{v:.{n}f}".replace(".", ",")


def overlay(img, cls, alpha):
    out = img.copy()
    m = cls > 0
    out[m] = ((1 - alpha) * out[m] + alpha * PALETTE[cls[m]]).astype(np.uint8)
    return out


def gt_for(post):
    """Seçilen örnek, kayıtlı bir KATE-CD örneğiyse gerçek etiketini bul."""
    for f in sorted(os.listdir(EX_DIR)):
        if f.endswith("_sonrasi.png"):
            ref = np.array(Image.open(os.path.join(EX_DIR, f)).convert("RGB"))
            if ref.shape == post.shape and np.array_equal(ref, post):
                g = os.path.join(EX_DIR, f.replace("_sonrasi.png", "_etiket.png"))
                if os.path.exists(g):
                    return np.array(Image.open(g)) > 0
    return None


def run(pre, post, label, hist, alpha):
    if pre is None or post is None:
        raise gr.Error("Önce iki görüntüyü de yükleyin (öncesi ve sonrası).")
    post = fit(post)
    pre = np.array(Image.fromarray(rgb(pre)).resize(post.shape[1::-1], Image.BILINEAR))
    t0 = time.time()
    cls, prob = predict(label, pre, post, hist)
    dt = time.time() - t0
    _, mode, kind, thr = MODELS[label]
    lines = [f"**Model:** {label}  ·  {dt * 1000:.0f} ms ({'GPU' if DEVICE == 'cuda' else 'CPU'})"]
    if kind == "ikili":
        lines.append(f"**Hasarlı alan oranı:** %{tr(100 * (cls > 0).mean())} (karar eşiği {tr(thr, 3)})")
    else:
        n_b = int((cls > 0).sum())
        lines.append(f"**Bina alanı oranı:** %{tr(100 * n_b / cls.size)}")
        if n_b:
            lines += ["", "| Sınıf | Bina alanındaki payı |", "|---|---|"]
            lines += [f"| {NAMES[c - 1]} | %{tr(100 * (cls == c).sum() / n_b)} |" for c in range(1, 5)]
            lines += ["", f"**Hasarlı (az + ağır + yıkılmış):** %{tr(100 * (cls >= 2).sum() / n_b)}"]
    gt = gt_for(post)
    gt_img = None
    if gt is not None:
        gt_img = overlay(post, gt.astype(np.uint8) * 4, alpha)
        pred = cls >= 2
        tp, fp, fn = (pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum()
        lines.append(f"\n**Bu örnekte gerçek etiketle karşılaştırma:** piksel F1 = {tr(2 * tp / max(2 * tp + fp + fn, 1), 2)}")
    return overlay(post, cls, alpha), gt_img, "\n".join(lines)


def default_hist(label):
    """Histogram eşleme, xBD modellerinde KATE-CD'de en iyi sonucu verdiği için açık; ince ayarlı model eşlemesiz
    eğitildiği (ve eşiği eşlemesiz seçildiği) için kapalı başlar. Kullanıcı yine de değiştirebilir."""
    return MODELS[label][1] == "siamese" and MODELS[label][2] != "ikili"


EXAMPLES = []
for f in sorted(os.listdir(EX_DIR)):
    if f.endswith("_oncesi.png"):
        EXAMPLES.append([os.path.join(EX_DIR, f), os.path.join(EX_DIR, f.replace("_oncesi", "_sonrasi"))])

with gr.Blocks(title="Deprem Hasar Tespiti") as demo:
    gr.Markdown(
        "# Uydu görüntüsünden deprem hasar tespiti\n"
        "Siamese U-Net (ResNet-34). xBD (10 afet: kasırga, yangın, sel, tsunami, volkan, deprem) ile eğitildi, 2023 Kahramanmaraş depremi (KATE-CD) ile test edildi.  \n"
        "Renkler: 🟩 hasarsız · 🟨 az hasarlı · 🟧 ağır hasarlı · 🟥 yıkılmış / hasarlı")
    with gr.Row():
        pre_in = gr.Image(label="Afet öncesi", type="numpy", height=360)
        post_in = gr.Image(label="Afet sonrası", type="numpy", height=360)
    with gr.Row():
        model_in = gr.Dropdown(list(MODELS), value=list(MODELS)[0], label="Model")
        hist_in = gr.Checkbox(value=default_hist(list(MODELS)[0]),
                              label="Öncesi görüntünün renklerini sonrasına eşle (histogram eşleme)")
        alpha_in = gr.Slider(0.2, 1.0, value=0.55, label="Renk yoğunluğu")
    btn = gr.Button("Hasarı tespit et", variant="primary")
    with gr.Row():
        out_img = gr.Image(label="Model tahmini", height=420)
        gt_img = gr.Image(label="Gerçek hasar etiketi (sadece KATE-CD örneklerinde)", height=420)
    out_md = gr.Markdown()
    btn.click(run, [pre_in, post_in, model_in, hist_in, alpha_in], [out_img, gt_img, out_md])
    model_in.change(lambda lab: gr.update(value=default_hist(lab)), model_in, hist_in)
    gr.Examples(EXAMPLES, [pre_in, post_in], label="Kahramanmaraş 2023 örnekleri (KATE-CD test bölümü, eğitimde hiç kullanılmadı)")

if __name__ == "__main__":
    demo.launch(inbrowser=True)
