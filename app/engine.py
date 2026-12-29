"""查重引擎：多视图语义召回 + 局部特征/哈希/标题复核 + 分数融合。

流程：
1. 新品图生成 full/product/masked 三个视图，分别提 DINOv2 向量
2. 与库里全部视图向量做余弦检索，按 SPU 聚合（同一款多图取最优）
3. 对 Top 候选做 ORB 局部匹配 + 哈希/颜色/标题复核
4. 融合为 0-1 分数并给出三档判断，中间档进人工复核
"""
import csv
import io
import logging
import math
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image

from . import config, store
from .embeddings import Embedder
from .features import (classic_features, classic_similarity, load_image,
                       make_views, orb_score, title_similarity)

log = logging.getLogger("dedup.engine")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


def verdict(score):
    if score >= config.THRESH_HIGH:
        return "高度疑似重复"
    if score >= config.THRESH_SUSPECT:
        return "疑似重复，建议人工确认"
    if score >= config.THRESH_REVIEW:
        return "较相似，建议人工看一眼"
    return "未发现明显重复"


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-30, min(30, x))))


def dino_to_prob(cos):
    """DINOv2 余弦 -> 概率化分数。中心点/斜率可用校准工具按真实数据调整。"""
    center = float(os.environ.get("DEDUP_DINO_CENTER", "0.74"))
    slope = float(os.environ.get("DEDUP_DINO_SLOPE", "0.06"))
    return _sigmoid((cos - center) / slope)


class Engine:
    def __init__(self):
        self.embedder = Embedder()
        self._cache = None  # (products_by_id, ids, views, matrix)

    def invalidate(self):
        self._cache = None

    def _index(self):
        if self._cache is None:
            products = {p["id"]: p for p in store.all_products()}
            ids, views, mat = store.embedding_matrix()
            self._cache = (products, ids, views, mat)
        return self._cache

    # ---------- 建库 ----------
    def add_image(self, img, sku="", spu="", title="", image_ref=""):
        views = make_views(img)
        view_vectors = {}
        vecs = self.embedder.embed(list(views.values()))
        if vecs is not None:
            view_vectors = dict(zip(views.keys(), vecs))
        pid = store.add_product(sku, spu, title, image_ref, img,
                                classic_features(img), view_vectors)
        if pid:
            self.invalidate()
        return pid

    def _add_many(self, items):
        """批量建库：所有视图一起批量推理，比逐张快数倍。items 为 dict 列表。"""
        added = skipped = 0
        prepared = []
        all_views = []
        for it in items:
            views = make_views(it["img"])
            prepared.append((it, list(views.keys())))
            all_views.extend(views.values())
        vecs = self.embedder.embed(all_views) if all_views else None
        pos = 0
        for it, view_names in prepared:
            view_vectors = {}
            if vecs is not None:
                for name in view_names:
                    view_vectors[name] = vecs[pos]; pos += 1
            pid = store.add_product(it.get("sku", ""), it.get("spu", ""),
                                    it.get("title", ""), it.get("image_ref", ""),
                                    it["img"], classic_features(it["img"]),
                                    view_vectors)
            if pid: added += 1
            else: skipped += 1
        if added:
            self.invalidate()
        return added, skipped

    def import_rows(self, rows, base_dir=""):
        skipped = failed = 0
        errors = []
        items = []
        for i, row in enumerate(rows, start=2):
            image = _pick(row, "image")
            images = [x.strip() for x in re.split(r"[;；\n]", image) if x.strip()]
            if not images:
                skipped += 1; continue
            for ref in images:
                r = ref
                if base_dir and not r.startswith(("http://", "https://")) and not os.path.isabs(r):
                    r = str(Path(base_dir) / r)
                try:
                    items.append({"img": load_image(r), "sku": _pick(row, "sku"),
                                  "spu": _pick(row, "spu"), "title": _pick(row, "title"),
                                  "image_ref": r})
                except Exception as e:
                    failed += 1
                    if len(errors) < 10:
                        errors.append(f"第{i}行 {ref[:80]}: {e}")
        added = 0
        for i in range(0, len(items), 64):
            a, s = self._add_many(items[i:i + 64])
            added += a; skipped += s
        store.audit("import", f"added={added} skipped={skipped} failed={failed}")
        return {"added": added, "skipped": skipped, "failed": failed, "errors": errors}

    def import_csv_text(self, text, base_dir=""):
        return self.import_rows(list(csv.DictReader(io.StringIO(text))), base_dir)

    def import_xlsx_bytes(self, data: bytes):
        from openpyxl import load_workbook
        wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            return {"added": 0, "skipped": 0, "failed": 0, "errors": ["空表"]}
        header = [str(c).strip() if c is not None else "" for c in rows[0]]
        dicts = [dict(zip(header, ["" if c is None else str(c) for c in r]))
                 for r in rows[1:]]
        return self.import_rows(dicts)

    def index_folder(self, folder):
        files = [p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXTS]
        added = skipped = failed = 0
        items = []
        for p in files:
            sku = re.sub(r"[_-]\d+$", "", p.stem)
            try:
                items.append({"img": load_image(str(p)), "sku": sku,
                              "image_ref": str(p)})
            except Exception:
                failed += 1
        for i in range(0, len(items), 64):
            a, s = self._add_many(items[i:i + 64])
            added += a; skipped += s
        store.audit("index_folder", f"{folder} added={added}")
        return {"found": len(files), "added": added, "skipped": skipped, "failed": failed}

    # ---------- 查重 ----------
    def query(self, img: Image.Image, title="", topk=20, rerank=30):
        products, ids, views, mat = self._index()
        if not products:
            return []
        q_views = make_views(img)
        q_classic = classic_features(img)
        q_vecs = self.embedder.embed(list(q_views.values()))

        # 1) 语义召回：每个库内产品取所有视图对中的最高余弦
        dino_cos = {}
        if q_vecs is not None and mat is not None and len(ids):
            sims = mat @ q_vecs.T          # (库视图数, 查询视图数)
            best = sims.max(axis=1)
            for pid, cos in zip(ids, best):
                if pid not in dino_cos or cos > dino_cos[pid]:
                    dino_cos[pid] = float(cos)

        # 2) 候选集：语义 Top + 哈希 Top（兜底同图）
        classic = {}
        for pid, p in products.items():
            classic[pid] = classic_similarity(q_classic, p["classic"])
        cand = set(sorted(dino_cos, key=lambda k: -dino_cos[k])[:max(rerank, topk)])
        cand |= set(sorted(classic, key=lambda k: -classic[k]["score"])[:topk])

        # 3) 复核与融合
        results = []
        for pid in cand:
            p = products[pid]
            cos = dino_cos.get(pid)
            detail = {}
            if cos is not None:
                detail["dino_cos"] = round(cos, 3)
                semantic = dino_to_prob(cos)
            else:
                semantic = None
            detail["classic"] = round(classic[pid]["score"], 3)
            detail["color"] = round(classic[pid]["color"], 3)
            orb = 0.0
            # 只对语义或哈希有希望的候选做 ORB，省算力
            if (semantic or 0) > 0.25 or classic[pid]["score"] > 0.65:
                try:
                    cand_img = load_image(str(config.DATA_DIR / "images" / p["image_file"]))
                    orb = orb_score(q_views["product"], cand_img)
                except Exception:
                    orb = 0.0
            detail["orb"] = round(orb, 3)
            ts = title_similarity(title, p["title"] or "")
            if title:
                detail["title"] = round(ts, 3)

            if semantic is not None:
                # ORB 只做加分不做惩罚：换角度时局部匹配可能为零，不应拖低语义判断
                score = 0.78 * semantic + 0.22 * classic[pid]["score"]
                score = score + 0.08 * orb * (1 - score)
            else:
                score = classic[pid]["score"]
            if title and p["title"]:
                score = 0.88 * score + 0.12 * ts
            score = round(float(min(1.0, score)), 4)
            results.append({
                "sku": p["sku"], "spu": p["spu"], "title": p["title"],
                "image_ref": p["image_ref"], "thumb": p["thumb"],
                "score": score, "detail": detail, "verdict": verdict(score),
                "model_degraded": semantic is None,
            })
        # 同 SPU 聚合取最高
        best = {}
        for r in results:
            key = r["spu"] or r["sku"]
            if key not in best or r["score"] > best[key]["score"]:
                best[key] = r
        return sorted(best.values(), key=lambda x: -x["score"])[:topk]

    # ---------- 库内查重 ----------
    def internal_duplicates(self, threshold=None, limit=200):
        """找出库里互相疑似重复的款（按 SPU 聚类），用于清理历史重复上架。"""
        threshold = threshold or config.THRESH_SUSPECT
        products, ids, views, mat = self._index()
        if mat is None or not len(ids):
            return {"groups": [], "note": "语义向量为空，请先开启模型重新建库"}
        # 每款取 product 视图向量（没有则取任意视图）
        spu_vec, spu_info = {}, {}
        for pid, view, vec in zip(ids, views, mat):
            p = products.get(pid)
            if not p:
                continue
            key = p["spu"] or p["sku"]
            if key not in spu_vec or view == "product":
                spu_vec[key] = vec
                spu_info[key] = {"spu": p["spu"], "sku": p["sku"], "title": p["title"]}
        keys = list(spu_vec)
        M = np.stack([spu_vec[k] for k in keys])
        sims = M @ M.T
        parent = {k: k for k in keys}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        pairs = []
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                prob = dino_to_prob(float(sims[i, j]))
                if prob >= threshold:
                    parent[find(keys[i])] = find(keys[j])
                    pairs.append({"a": keys[i], "b": keys[j],
                                  "dino_cos": round(float(sims[i, j]), 3),
                                  "score": round(prob, 3)})
        groups = {}
        for k in keys:
            groups.setdefault(find(k), []).append(spu_info[k])
        dup_groups = [g for g in groups.values() if len(g) > 1]
        dup_groups.sort(key=len, reverse=True)
        return {"groups": dup_groups[:limit], "pairs": pairs[:limit],
                "total_spu": len(keys), "duplicate_groups": len(dup_groups)}

    # ---------- 校准 ----------
    def calibrate(self, labeled):
        """labeled: [{score, is_duplicate}]，输出各分数线的准确率/召回率与建议阈值。"""
        if not labeled:
            return {"error": "没有标注数据"}
        rows = []
        for t in [round(0.50 + 0.02 * i, 2) for i in range(25)]:
            tp = sum(1 for x in labeled if x["score"] >= t and x["is_duplicate"])
            fp = sum(1 for x in labeled if x["score"] >= t and not x["is_duplicate"])
            fn = sum(1 for x in labeled if x["score"] < t and x["is_duplicate"])
            precision = tp / (tp + fp) if tp + fp else 1.0
            recall = tp / (tp + fn) if tp + fn else 1.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
            rows.append({"threshold": t, "precision": round(precision, 3),
                         "recall": round(recall, 3), "f1": round(f1, 3)})
        best = max(rows, key=lambda r: r["f1"])
        return {"table": rows, "suggested_threshold": best["threshold"],
                "samples": len(labeled)}


COL_ALIASES = {
    "sku": ["sku", "商品编码", "货号", "商家编码", "asin"],
    "spu": ["spu", "款号", "父体", "parent_sku"],
    "title": ["title", "标题", "商品标题", "名称", "产品名称", "name"],
    "image": ["image_url", "image", "图片链接", "图片", "主图", "主图链接", "image_path", "图片路径", "url"],
}


def _pick(row, field):
    for alias in COL_ALIASES[field]:
        for k, v in row.items():
            if k and str(k).strip().lower() == alias.lower() and v:
                return str(v).strip()
    for k, v in row.items():
        if k and v and any(a.lower() in str(k).lower() for a in COL_ALIASES[field]):
            return str(v).strip()
    return ""
