"""KATE-CD (2023 Kahramanmaraş depremi) için veri yükleme, tahmin ve ölçüt yardımcıları.

KATE-CD: Hugging Face `cscrs/kate-cd`. 512x512 öncesi/sonrası uydu görüntüsü çiftleri ve ikili hasar etiketi
(1 = hasarlı, 0 = hasarsız / arka plan). Bölümler: train / validation / test.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

HF_ID = "cscrs/kate-cd"


# --------------------------------------------------------------------------------------------
# Veri
# --------------------------------------------------------------------------------------------
def _rgb(a):
    a = np.asarray(a)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    return np.ascontiguousarray(a[..., :3]).astype(np.uint8)


def _label(a):
    m = np.asarray(a)
    if m.ndim == 3:
        m = m[..., 0]
    return (m > 0).astype(np.uint8)


def load_katecd(cache_dir):
    """KATE-CD'yi indirir (ilk seferde) ve bölüm başına numpy dizilerine çevirir.

    Dönüş: {bölüm: {"pre": N×H×W×3 uint8, "post": ..., "y": N×H×W uint8}}
    Diziler cache_dir/katecd_<bölüm>.npz olarak saklanır, sonraki çalıştırmalar hızlı açılır.
    """
    os.makedirs(cache_dir, exist_ok=True)
    out, missing = {}, []
    for split in ("train", "validation", "test"):
        p = os.path.join(cache_dir, f"katecd_{split}.npz")
        if os.path.exists(p):
            d = np.load(p)
            out[split] = {k: d[k] for k in ("pre", "post", "y")}
        else:
            missing.append(split)
    if missing:
        from datasets import load_dataset
        ds = load_dataset(HF_ID)
        for split in missing:
            s = ds[split]
            pre = np.stack([_rgb(e["pre_image"]) for e in s])
            post = np.stack([_rgb(e["post_image"]) for e in s])
            y = np.stack([_label(e["label"]) for e in s])
            np.savez(os.path.join(cache_dir, f"katecd_{split}.npz"), pre=pre, post=post, y=y)
            out[split] = {"pre": pre, "post": post, "y": y}
    return out


def match_histogram(src, ref):
    """src görüntüsünün her kanalının dağılımını ref'inkine eşler (radyometrik normalizasyon).

    Öncesi ve sonrası görüntüler farklı tarih, mevsim ve uydu ile çekildiği için renkleri farklı.
    Siamese model bu farkı "değişim" sanabiliyor; öncesini sonrasının renk dağılımına eşlemek bunu azaltır.
    """
    out = np.empty_like(src)
    for c in range(src.shape[-1]):
        s = src[..., c].ravel()
        r = ref[..., c].ravel()
        s_vals, s_idx, s_cnt = np.unique(s, return_inverse=True, return_counts=True)
        r_vals, r_cnt = np.unique(r, return_counts=True)
        s_q = np.cumsum(s_cnt) / s.size
        r_q = np.cumsum(r_cnt) / r.size
        out[..., c] = np.interp(s_q, r_q, r_vals)[s_idx].reshape(src.shape[:-1]).round().astype(src.dtype)
    return out


# --------------------------------------------------------------------------------------------
# Tahmin
# --------------------------------------------------------------------------------------------
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def gpu_norm(imgs, device):
    """N×H×W×3 (uint8 ya da float 0-255) -> ImageNet normalizasyonlu N×3×H×W tensör (cihazda)."""
    t = imgs if torch.is_tensor(imgs) else torch.as_tensor(np.ascontiguousarray(imgs))
    t = t.to(device, non_blocking=True)
    t = t.permute(0, 3, 1, 2).float() / 255.0
    return (t - _MEAN.to(device)) / _STD.to(device)

def damage_logit(logits):
    """5 sınıflı çıktıdan ikili "hasarlı" logit'i: log P(az+ağır+yıkılmış) - log P(arka plan+hasarsız)."""
    return torch.logsumexp(logits[:, 2:], 1) - torch.logsumexp(logits[:, :2], 1)


@torch.no_grad()
def predict_damage_prob(model, mode, pre, post, device, batch=8, hist_match=False, tta=False):
    """pre, post: N×H×W×3 uint8 -> N×H×W hasar olasılığı (float16)."""
    model.eval()
    out = []
    for i in range(0, len(post), batch):
        a, b = pre[i:i + batch], post[i:i + batch]
        if hist_match:
            a = np.stack([match_histogram(x, y) for x, y in zip(a, b)])
        tp, tq = gpu_norm(a, device), gpu_norm(b, device)
        views = [(lambda t: t, lambda t: t)]
        if tta:
            views += [(lambda t: t.flip(-1), lambda t: t.flip(-1)), (lambda t: t.flip(-2), lambda t: t.flip(-2))]
        acc = 0
        for f, finv in views:
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                lg = model(f(tp) if mode == "siamese" else None, f(tq)).float()
            acc = acc + finv(torch.sigmoid(damage_logit(lg)))
        out.append((acc / len(views)).half().cpu().numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------------------------
# Ölçütler
# --------------------------------------------------------------------------------------------
def pixel_metrics(prob, y, thr):
    p = np.asarray(prob, dtype=np.float32) >= thr
    t = y.astype(bool)
    tp = int((p & t).sum()); fp = int((p & ~t).sum()); fn = int((~p & t).sum())
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    return {"precision": P, "recall": R, "f1": 2 * tp / max(2 * tp + fp + fn, 1), "iou": tp / max(tp + fp + fn, 1)}


def region_metrics(prob, y, thr, min_overlap=0.25, min_pred_px=50):
    """Bölge (bağlantılı bileşen) bazında ölçüt.

    KATE-CD hasarı kaba poligonlarla etiketliyor, model ise bina biçiminde maske çiziyor; piksel F1 bu biçim
    farkını da cezalandırıyor. Bölge ölçütü "hasarlı yapıyı bulduk mu?" sorusunu soruyor:
    - recall    : gerçek hasar bölgelerinin kaçının en az %min_overlap'i tahminle örtüşüyor
    - precision : tahmin edilen bölgelerin (>= min_pred_px piksel) kaçının en az %min_overlap'i gerçek hasarın içinde
    """
    found = total_gt = correct = total_pred = 0
    for pr, t in zip(np.asarray(prob, dtype=np.float32) >= thr, y.astype(bool)):
        lab, n = ndimage.label(t)
        if n:
            ov = ndimage.sum(pr, lab, index=np.arange(1, n + 1)) / ndimage.sum(np.ones_like(pr), lab, index=np.arange(1, n + 1))
            found += int((ov >= min_overlap).sum()); total_gt += n
        lab, n = ndimage.label(pr)
        if n:
            size = ndimage.sum(np.ones_like(pr), lab, index=np.arange(1, n + 1))
            inside = ndimage.sum(t, lab, index=np.arange(1, n + 1)) / np.maximum(size, 1)
            keep = size >= min_pred_px
            correct += int(((inside >= min_overlap) & keep).sum()); total_pred += int(keep.sum())
    P = correct / max(total_pred, 1); R = found / max(total_gt, 1)
    return {"bolge_precision": P, "bolge_recall": R, "bolge_f1": 2 * P * R / max(P + R, 1e-9)}


THR_GRID = np.round(np.concatenate([np.arange(0.05, 0.95, 0.05), np.arange(0.95, 0.999, 0.005)]), 3)


def best_threshold(prob, y, grid=THR_GRID):
    """Piksel F1'i en yükselten eşik (sadece doğrulama bölümünde kullanılır).

    Tüm eşikler tek geçişte hesaplanır: olasılıklar eşik sınırlarıyla histograma ayrılır,
    "olasılık >= t" sayıları kümülatif toplamdan okunur.
    """
    p = np.asarray(prob, dtype=np.float32).ravel()
    t = np.asarray(y).ravel().astype(bool)
    edges = np.concatenate([[-1.0], grid, [2.0]])
    pos = np.histogram(p[t], bins=edges)[0]
    neg = np.histogram(p[~t], bins=edges)[0]
    tp = np.cumsum(pos[::-1])[::-1][1:]      # >= grid[k]
    fp = np.cumsum(neg[::-1])[::-1][1:]
    fn = t.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    i = int(np.argmax(f1))
    return float(grid[i]), float(f1[i])


def pad32(t):
    H, W = t.shape[-2:]
    ph, pw = (-H) % 32, (-W) % 32
    return (F.pad(t, (0, pw, 0, ph), mode="reflect") if (ph or pw) else t), H, W
