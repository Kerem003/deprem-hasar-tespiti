"""Model ağırlıklarını yükler.

GitHub'ın dosya boyutu sınırı nedeniyle ağırlıklar repoda yarı hassasiyetli (FP16) ve 20 MB'lık parçalar hâlinde durur:
models/siamese_v2.pth.parca1, .parca2, ... Parçalar bellekte birleştirilir, elle bir işlem gerekmez.
Aynı klasörde tam dosya (ör. models/siamese_v2.pth) varsa o kullanılır; yeniden eğitilen modeller böyle kaydedilir.

Parçaları models/*.pth dosyalarından yeniden üretmek için: python src/agirliklar.py
"""
import glob
import io
import os

import torch

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
PARCA_BOYUTU = 20 * 1024 * 1024


def _parcalar(fname):
    yol = glob.glob(glob.escape(os.path.join(MODEL_DIR, fname)) + ".parca*")
    return sorted(yol, key=lambda p: int(p.rsplit(".parca", 1)[1]))


def agirlik_var(fname):
    return os.path.exists(os.path.join(MODEL_DIR, fname)) or bool(_parcalar(fname))


def agirlik_yukle(fname, map_location="cpu"):
    """models/fname ya da parçalarından state_dict döndürür."""
    tam = os.path.join(MODEL_DIR, fname)
    if os.path.exists(tam):
        return torch.load(tam, map_location=map_location)
    parcalar = _parcalar(fname)
    if not parcalar:
        raise FileNotFoundError(f"{fname} bulunamadı: {MODEL_DIR} içinde ne tam dosya ne de .parca dosyaları var.")
    return torch.load(io.BytesIO(b"".join(open(p, "rb").read() for p in parcalar)), map_location=map_location)


def parcala(fname):
    """models/fname dosyasını FP16'ya çevirip parçalara böler."""
    sd = torch.load(os.path.join(MODEL_DIR, fname), map_location="cpu")
    buf = io.BytesIO()
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in sd.items()}, buf)
    veri = buf.getvalue()
    for p in _parcalar(fname):
        os.remove(p)
    for i in range(0, len(veri), PARCA_BOYUTU):
        with open(os.path.join(MODEL_DIR, f"{fname}.parca{i // PARCA_BOYUTU + 1}"), "wb") as f:
            f.write(veri[i:i + PARCA_BOYUTU])
    print(f"{fname}: {len(veri) / 1e6:.0f} MB, {len(_parcalar(fname))} parça")


if __name__ == "__main__":
    for yol in sorted(glob.glob(os.path.join(MODEL_DIR, "*.pth"))):
        parcala(os.path.basename(yol))
