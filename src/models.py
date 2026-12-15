"""xBD deprem hasar tespiti projesi: hasar modelleri ve ölçütler (Adım 6)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

N_CLASSES = 5   # 0 arka plan, 1 hasarsız, 2 az, 3 ağır, 4 yıkılmış
IGNORE = 255


def conv_bn_relu(cin, cout, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DecoderBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(conv_bn_relu(cin + cskip, cout), conv_bn_relu(cout, cout))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class DamageUNet(nn.Module):
    """Hasar segmentasyon modeli.

    mode="post"    : sadece afet sonrası görüntü (baseline)
    mode="siamese" : öncesi ve sonrası aynı kodlayıcıdan (ortak ağırlık) geçer; her ölçekte
                     [öncesi, sonrası, |sonrası - öncesi|] özellikleri birleştirilip 1x1 konvolüsyonla sıkıştırılır.
    """

    def __init__(self, mode="siamese", encoder="resnet34", encoder_weights="imagenet", n_classes=N_CLASSES,
                 decoder_channels=(256, 128, 64, 32, 16)):
        super().__init__()
        assert mode in ("post", "siamese")
        self.mode = mode
        self.encoder = smp.encoders.get_encoder(encoder, in_channels=3, depth=5, weights=encoder_weights)
        enc_ch = list(self.encoder.out_channels)[1:]          # ör. [64, 64, 128, 256, 512]
        mult = 3 if mode == "siamese" else 1
        self.fuse = nn.ModuleList([nn.Sequential(nn.Conv2d(c * mult, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
                                   for c in enc_ch])
        skips = enc_ch[::-1][1:] + [0]                         # [256, 128, 64, 64, 0]
        cin = enc_ch[-1]
        blocks = []
        for cs, co in zip(skips, decoder_channels):
            blocks.append(DecoderBlock(cin, cs, co))
            cin = co
        self.decoder = nn.ModuleList(blocks)
        self.head = nn.Conv2d(cin, n_classes, 3, padding=1)

    def features(self, pre, post):
        fq = self.encoder(post)[1:]
        if self.mode == "post":
            return [f(q) for f, q in zip(self.fuse, fq)]
        fp = self.encoder(pre)[1:]
        return [f(torch.cat([p, q, (q - p).abs()], dim=1)) for f, p, q in zip(self.fuse, fp, fq)]

    def forward(self, pre, post):
        feats = self.features(pre, post)
        x = feats[-1]
        skips = feats[::-1][1:] + [None]
        for block, s in zip(self.decoder, skips):
            x = block(x, s)
        return self.head(x)

    def load_encoder_from_loc(self, state_dict):
        """Adım 5'teki lokalizasyon U-Net'inin kodlayıcı ağırlıklarını yükler."""
        enc = {k[len("encoder."):]: v for k, v in state_dict.items() if k.startswith("encoder.")}
        enc = {k: v for k, v in enc.items() if not k.startswith("fc.")}
        res = nn.Module.load_state_dict(self.encoder, enc, strict=False)
        return len(enc), len(res.missing_keys)


class DamageLoss(nn.Module):
    """Ağırlıklı çapraz entropi + çok sınıflı Dice (255 = yok sayılır)."""

    def __init__(self, class_weights, dice_weight=1.0):
        super().__init__()
        self.register_buffer("w", torch.as_tensor(class_weights, dtype=torch.float32))
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.w, ignore_index=IGNORE)
        valid = (target != IGNORE)
        prob = logits.softmax(1) * valid[:, None]
        t = F.one_hot(target.clamp(max=N_CLASSES - 1), N_CLASSES).permute(0, 3, 1, 2).float() * valid[:, None]
        inter = (prob * t).sum((0, 2, 3))
        denom = prob.sum((0, 2, 3)) + t.sum((0, 2, 3))
        dice = 1 - ((2 * inter + 1) / (denom + 1))[1:].mean()   # arka plan hariç
        return ce + self.dice_weight * dice


class XViewScore:
    """xView2 tarzı piksel bazlı ölçüt.

    loc_f1   : bina (sınıf>0) var/yok F1
    dmg_f1   : bina piksellerinde 4 hasar sınıfının F1'lerinin harmonik ortalaması
    score    : 0.3 * loc_f1 + 0.7 * dmg_f1 (yarışma skoru)
    bin_f1   : bina piksellerinde hasarlı (2-4) / hasarsız (1) ikili F1 (KATE-CD ile karşılaştırma için)
    """

    def __init__(self):
        self.loc = np.zeros(3)                 # tp, fp, fn
        self.cls = np.zeros((N_CLASSES, 3))
        self.bin = np.zeros(3)

    @staticmethod
    def _tpfpfn(p, t):
        return np.array([(p & t).sum().item(), (p & ~t).sum().item(), (~p & t).sum().item()], dtype=np.float64)

    @torch.no_grad()
    def update(self, logits, target):
        valid = target != IGNORE
        pred = logits.argmax(1)
        self.loc += self._tpfpfn((pred > 0) & valid, (target > 0) & valid)
        bld = (target > 0) & valid
        pd = logits[:, 1:].argmax(1) + 1                       # bina piksellerinde sadece hasar sınıfları arasında seç
        for c in range(1, N_CLASSES):
            self.cls[c] += self._tpfpfn((pd == c) & bld, (target == c) & bld)
        self.bin += self._tpfpfn((pd >= 2) & bld, (target >= 2) & bld)

    @staticmethod
    def f1(tp, fp, fn):
        return 2 * tp / max(2 * tp + fp + fn, 1)

    def result(self):
        loc_f1 = self.f1(*self.loc)
        per = [self.f1(*self.cls[c]) for c in range(1, N_CLASSES)]
        dmg_f1 = len(per) / sum(1 / max(f, 1e-6) for f in per)
        return {"score": 0.3 * loc_f1 + 0.7 * dmg_f1, "loc_f1": loc_f1, "dmg_f1": dmg_f1,
                "f1_hasarsiz": per[0], "f1_az": per[1], "f1_agir": per[2], "f1_yikilmis": per[3],
                "bin_f1": self.f1(*self.bin)}
