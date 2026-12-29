"""传统视觉特征 + 前景分割 + 多视图生成。

语义模型负责“同款换角度/换背景/换场景”的召回；
这里的哈希、颜色、ORB 局部特征负责复核与降级兜底。
"""
import io
import math
import re
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

_DCT = None


def load_image(source) -> Image.Image:
    if isinstance(source, (str, Path)) and str(source).startswith(("http://", "https://")):
        req = urllib.request.Request(str(source), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            source = io.BytesIO(r.read())
    elif isinstance(source, bytes):
        source = io.BytesIO(source)
    img = ImageOps.exif_transpose(Image.open(source))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img).convert("RGB")
    return img.convert("RGB")


def foreground_mask(img: Image.Image) -> np.ndarray:
    """估计产品前景。优先用 GrabCut，失败时退回边框背景色距离法。"""
    small = img.copy()
    small.thumbnail((384, 384))
    arr = np.asarray(small)
    mask = None
    try:
        import cv2
        h, w = arr.shape[:2]
        rect = (max(1, int(w * 0.04)), max(1, int(h * 0.04)),
                int(w * 0.92), int(h * 0.92))
        gc_mask = np.zeros((h, w), np.uint8)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), gc_mask, rect,
                    bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
        mask = np.where((gc_mask == 2) | (gc_mask == 0), 0, 1).astype(np.uint8)
        if mask.mean() < 0.03 or mask.mean() > 0.97:
            mask = None
    except Exception:
        mask = None
    if mask is None:
        border = np.concatenate([
            arr[:5].reshape(-1, 3), arr[-5:].reshape(-1, 3),
            arr[:, :5].reshape(-1, 3), arr[:, -5:].reshape(-1, 3)])
        bg_color = np.median(border, axis=0)
        dist = np.linalg.norm(arr.astype(np.float64) - bg_color, axis=2)
        mask = (dist > 32).astype(np.uint8)
    # 放大回原图尺寸
    m = Image.fromarray(mask * 255).resize(img.size, Image.NEAREST)
    return np.asarray(m) > 0


def _bbox_crop(img: Image.Image, mask: np.ndarray, pad=0.07) -> Image.Image:
    ys, xs = np.where(mask)
    if len(xs) < 100:
        return img
    w, h = img.size
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    px, py = (x1 - x0) * pad + 4, (y1 - y0) * pad + 4
    box = (max(0, int(x0 - px)), max(0, int(y0 - py)),
           min(w, int(x1 + px)), min(h, int(y1 + py)))
    if box[2] - box[0] < w * 0.12 or box[3] - box[1] < h * 0.12:
        return img
    return img.crop(box)


def make_views(img: Image.Image) -> dict:
    """一张产品图生成多个视图，分别提向量，查询时取最优匹配。

    - full:    原图（保留场景信息）
    - product: 前景裁剪（去掉大部分背景，抗换场景）
    - masked:  背景置白（只留产品本体，抗换背景）
    """
    mask = foreground_mask(img)
    product = _bbox_crop(img, mask)
    arr = np.asarray(img).copy()
    arr[~mask] = 255
    masked = _bbox_crop(Image.fromarray(arr), mask)
    return {"full": img, "product": product, "masked": masked}


def _dct_matrix(n=32):
    global _DCT
    if _DCT is None:
        m = np.zeros((n, n))
        for k in range(n):
            for i in range(n):
                m[k, i] = math.cos((2 * i + 1) * k * math.pi / (2 * n))
        m[0, :] *= 1 / math.sqrt(2)
        _DCT = m * math.sqrt(2 / n)
    return _DCT


def _phash(gray: Image.Image) -> int:
    small = np.asarray(gray.resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = _dct_matrix()
    block = (d @ small @ d.T)[:8, :8]
    med = np.median(block[1:, :])
    val = 0
    for b in (block > med).flatten():
        val = (val << 1) | int(b)
    return val


def _dhash(gray: Image.Image) -> int:
    small = np.asarray(gray.resize((9, 8), Image.LANCZOS), dtype=np.float64)
    val = 0
    for b in (small[:, 1:] > small[:, :-1]).flatten():
        val = (val << 1) | int(b)
    return val


def classic_features(img: Image.Image) -> dict:
    views = make_views(img)
    prod = views["product"]
    gray = prod.convert("L")
    hsv = np.asarray(prod.resize((128, 128), Image.LANCZOS).convert("HSV"), dtype=np.float64)
    fg = ~((hsv[:, :, 2] > 240) & (hsv[:, :, 1] < 30))
    if fg.sum() < 300:
        fg = np.ones(fg.shape, dtype=bool)
    hist_hs, _, _ = np.histogram2d(hsv[:, :, 0][fg], hsv[:, :, 1][fg],
                                   bins=[18, 4], range=[[0, 256], [0, 256]])
    hist_v, _ = np.histogram(hsv[:, :, 2][fg], bins=8, range=[0, 256])
    hist = np.concatenate([hist_hs.flatten() * 0.8, hist_v * 0.2])
    hist = hist / (hist.sum() + 1e-9)
    vec = np.asarray(gray.resize((24, 24), Image.LANCZOS), dtype=np.float64).flatten()
    vec = vec - vec.mean()
    n = np.linalg.norm(vec)
    return {
        "phash": _phash(gray),
        "dhash": _dhash(gray),
        "hist": hist.tolist(),
        "vec": (vec / n if n else vec).tolist(),
    }


def _hash_sim(a, b):
    return 1.0 - bin(int(a) ^ int(b)).count("1") / 64.0


def classic_similarity(f1, f2) -> dict:
    ph = _hash_sim(f1["phash"], f2["phash"])
    dh = _hash_sim(f1["dhash"], f2["dhash"])
    hist = float(np.minimum(np.array(f1["hist"]), np.array(f2["hist"])).sum())
    vec = float(max(0.0, np.dot(np.array(f1["vec"]), np.array(f2["vec"]))))
    return {"score": 0.42 * ph + 0.20 * dh + 0.20 * vec + 0.18 * hist,
            "phash": ph, "dhash": dh, "color": hist, "thumb": vec}


def orb_score(img_a: Image.Image, img_b: Image.Image) -> float:
    """ORB 局部特征匹配：同款换角度时，局部纹理/图案仍能对上。返回 0-1。"""
    try:
        import cv2
        orb = cv2.ORB_create(nfeatures=800)
        def desc(img):
            g = cv2.cvtColor(np.asarray(img.resize((512, 512))), cv2.COLOR_RGB2GRAY)
            _, d = orb.detectAndCompute(g, None)
            return d
        d1, d2 = desc(img_a), desc(img_b)
        if d1 is None or d2 is None or len(d1) < 8 or len(d2) < 8:
            return 0.0
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        matches = bf.knnMatch(d1, d2, k=2)
        good = 0
        for pair in matches:
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good += 1
        return min(1.0, good / max(20.0, min(len(d1), len(d2)) * 0.35))
    except Exception:
        return 0.0


def title_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    norm = lambda s: re.sub(r"[^a-z0-9\u4e00-\u9fff ]", " ", s.lower())
    ta, tb = set(norm(a).split()), set(norm(b).split())
    jacc = len(ta & tb) / len(ta | tb) if ta and tb else 0.0
    return max(jacc, SequenceMatcher(None, norm(a), norm(b)).ratio())
