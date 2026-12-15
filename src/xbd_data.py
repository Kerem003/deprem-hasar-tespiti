"""xBD deprem hasar tespiti projesi: veri yükleme yardımcıları (sürüm 2, Adım 5).

Adım 4'teki sürüme göre farklar:
- Görüntüler JPEG (kalite 95) olarak çıkarılıyor ve OpenCV ile okunuyor: PNG'ye göre birkaç kat hızlı.
- Dataset sadece gereken görüntüleri okuyor (lokalizasyon için sadece "öncesi").
- disaster_of: 'train/images/hurricane-florence_00000001_...' gibi adlardan afet adını çıkarır.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

cv2.setNumThreads(0)   # DataLoader işçileriyle çakışmasın

TILE = 512
IGNORE = 255
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLASS_NAMES = ["Arka plan", "Hasarsız", "Az hasarlı", "Ağır hasarlı", "Yıkılmış"]
COLS = {"pre": "t1_image", "post": "t2_image", "dmg": "t2_mask", "name": "image_name"}


def disaster_of(name):
    return os.path.basename(str(name)).split("_")[0]


def safe_name(name):
    return str(name).replace("/", "_")


def _bytes(cell):
    return cell["bytes"] if isinstance(cell, dict) else cell


def _write_one(args):
    base, pre_b, post_b, dmg_b, quality = args
    for key, b in (("pre", pre_b), ("post", post_b)):
        p = f"{base}_{key}.jpg"
        if not os.path.exists(p):
            img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
            cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    p = f"{base}_dmg.png"
    if not os.path.exists(p):
        with open(p, "wb") as fh:
            fh.write(dmg_b)


def extract(parquet_files, out_dir, quality=95, workers=4, show_progress=True):
    """Parquet -> JPEG (öncesi/sonrası) + PNG (hasar maskesi). Var olan dosyalar atlanır."""
    os.makedirs(out_dir, exist_ok=True)
    it = parquet_files
    if show_progress:
        from tqdm.auto import tqdm
        it = tqdm(parquet_files, desc="Görüntüler çıkarılıyor")
    n = 0
    with ThreadPoolExecutor(workers) as ex:
        for path in it:
            pf = pq.ParquetFile(path)
            for rg in range(pf.num_row_groups):
                d = pf.read_row_group(rg, columns=[COLS["name"], COLS["pre"], COLS["post"], COLS["dmg"]]).to_pydict()
                jobs = [(os.path.join(out_dir, safe_name(nm)), _bytes(d[COLS["pre"]][i]), _bytes(d[COLS["post"]][i]),
                         _bytes(d[COLS["dmg"]][i]), quality) for i, nm in enumerate(d[COLS["name"]])]
                list(ex.map(_write_one, jobs))
                n += len(jobs)
    return n


def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img[..., ::-1]


def read_mask(path):
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 3:
        m = m[..., 0]
    m = m.astype(np.uint8)
    m[m > 4] = IGNORE
    return m


def augment(imgs, mask, rng):
    """imgs: görüntü listesi. Geometrik artırma hepsine ve maskeye aynı, renk artırması her görüntüye ayrı."""
    if rng.random() < 0.5:
        imgs, mask = [im[:, ::-1] for im in imgs], mask[:, ::-1]
    if rng.random() < 0.5:
        imgs, mask = [im[::-1] for im in imgs], mask[::-1]
    k = int(rng.integers(4))
    if k:
        imgs, mask = [np.rot90(im, k) for im in imgs], np.rot90(mask, k)

    def color(img):
        img = img.astype(np.float32)
        if rng.random() < 0.8:
            img = img * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)
        return np.clip(img, 0, 255)

    return [color(im) for im in imgs], np.ascontiguousarray(mask)


def to_tensor(img):
    img = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))


def denorm(t):
    img = t.detach().cpu().numpy().transpose(1, 2, 0) * STD + MEAN
    return np.clip(img * 255, 0, 255).astype(np.uint8)


class XBDTiles(Dataset):
    """xBD 512x512 parçaları.

    tiles   : tiles.csv satırları (ör. subset == 'train')
    img_dir : extract() çıktısı
    images  : okunacak görüntüler, ör. ("pre",) lokalizasyon için, ("pre", "post") hasar için
    train   : True ise konum kaydırma + artırma
    """

    def __init__(self, tiles, img_dir, images=("pre", "post"), train=False, jitter=128, seed=0):
        self.t = tiles.reset_index(drop=True)
        self.img_dir = img_dir
        self.images = tuple(images)
        self.train = train
        self.jitter = jitter
        self.seed = seed

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        r = self.t.iloc[i]
        base = os.path.join(self.img_dir, safe_name(r["name"]))
        mask = read_mask(base + "_dmg.png")
        imgs = [read_rgb(f"{base}_{k}.jpg") for k in self.images]
        rng = np.random.default_rng() if self.train else np.random.default_rng(self.seed + i)
        y, x = int(r["y"]), int(r["x"])
        if self.train and self.jitter:
            H, W = mask.shape
            y = int(np.clip(y + rng.integers(-self.jitter, self.jitter + 1), 0, H - TILE))
            x = int(np.clip(x + rng.integers(-self.jitter, self.jitter + 1), 0, W - TILE))
        sl = (slice(y, y + TILE), slice(x, x + TILE))
        imgs, mask = [im[sl] for im in imgs], mask[sl]
        if self.train:
            imgs, mask = augment(imgs, mask, rng)
        dmg = torch.from_numpy(mask.astype(np.int64))
        out = {k: to_tensor(im) for k, im in zip(self.images, imgs)}
        out["dmg"] = dmg
        out["loc"] = torch.where(dmg == IGNORE, dmg, (dmg > 0).long())
        out["name"] = r["name"]
        return out


def make_sampler(tiles, damaged_weight=4.0, empty_weight=0.5, num_samples=None):
    w = np.ones(len(tiles), dtype=np.float64)
    w[tiles["damaged_px"].to_numpy() > 0] = damaged_weight
    w[tiles["building_px"].to_numpy() == 0] = empty_weight
    return WeightedRandomSampler(torch.as_tensor(w), num_samples=num_samples or len(tiles), replacement=True)
