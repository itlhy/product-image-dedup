"""SQLite 存储（WAL 模式）：产品、多视图向量、反馈、审计、任务。

几万到几十万张图规模下 SQLite + numpy 全量向量检索足够；
再往上可把 embeddings 表迁到 pgvector / Milvus，接口不变。
"""
import hashlib
import json
import sqlite3
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from . import config

_lock = threading.Lock()


def _conn():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    (config.DATA_DIR / "images").mkdir(exist_ok=True)
    (config.DATA_DIR / "thumbs").mkdir(exist_ok=True)
    conn = sqlite3.connect(config.DATA_DIR / "dedup.db", timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS products (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        sku TEXT NOT NULL, spu TEXT DEFAULT '', title TEXT DEFAULT '',
        image_ref TEXT DEFAULT '', image_file TEXT DEFAULT '', thumb TEXT DEFAULT '',
        classic TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(sku, image_ref)
    );
    CREATE TABLE IF NOT EXISTS embeddings (
        product_id INTEGER NOT NULL, view TEXT NOT NULL, model TEXT NOT NULL,
        dim INTEGER NOT NULL, vector BLOB NOT NULL,
        PRIMARY KEY (product_id, view, model)
    );
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        query_name TEXT, sku TEXT, spu TEXT, score REAL,
        is_duplicate INTEGER, reviewer TEXT DEFAULT '',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS audit (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        action TEXT, detail TEXT, actor TEXT DEFAULT '',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    CREATE INDEX IF NOT EXISTS idx_products_spu ON products(spu);
    CREATE INDEX IF NOT EXISTS idx_embeddings_model ON embeddings(model);
    """)
    return conn


def audit(action, detail="", actor=""):
    with _lock:
        conn = _conn()
        conn.execute("INSERT INTO audit(action,detail,actor) VALUES(?,?,?)",
                     (action, str(detail)[:2000], actor))
        conn.commit(); conn.close()


def save_images(img: Image.Image, key: str):
    (config.DATA_DIR / "images").mkdir(parents=True, exist_ok=True)
    (config.DATA_DIR / "thumbs").mkdir(parents=True, exist_ok=True)
    h = hashlib.md5(key.encode()).hexdigest()
    img_file = f"{h}.jpg"
    thumb = f"{h}.jpg"
    p = config.DATA_DIR / "images" / img_file
    if not p.exists():
        im = img.copy(); im.thumbnail((1024, 1024))
        im.save(p, "JPEG", quality=88)
    t = config.DATA_DIR / "thumbs" / thumb
    if not t.exists():
        im = img.copy(); im.thumbnail((320, 320))
        im.save(t, "JPEG", quality=82)
    return img_file, thumb


def add_product(sku, spu, title, image_ref, img, classic, view_vectors: dict):
    """view_vectors: {view_name: np.ndarray}，可为空（降级模式）。返回 product_id 或 None（已存在）。"""
    sku = sku or Path(image_ref).stem or "unknown"
    img_file, thumb = save_images(img, sku + "|" + image_ref)
    with _lock:
        conn = _conn()
        try:
            cur = conn.execute(
                "INSERT OR IGNORE INTO products(sku,spu,title,image_ref,image_file,thumb,classic)"
                " VALUES(?,?,?,?,?,?,?)",
                (sku, spu or "", title or "", image_ref, img_file, thumb,
                 json.dumps(classic)))
            if cur.rowcount == 0:
                return None
            pid = cur.lastrowid
            for view, vec in (view_vectors or {}).items():
                v = np.asarray(vec, dtype=np.float32)
                conn.execute(
                    "INSERT OR REPLACE INTO embeddings(product_id,view,model,dim,vector)"
                    " VALUES(?,?,?,?,?)",
                    (pid, view, config.MODEL_NAME, len(v), v.tobytes()))
            conn.commit()
            return pid
        finally:
            conn.close()


def all_products():
    conn = _conn()
    try:
        rows = conn.execute("SELECT * FROM products").fetchall()
    finally:
        conn.close()
    out = []
    for r in rows:
        d = dict(r); d["classic"] = json.loads(d["classic"]); out.append(d)
    return out


def embedding_matrix(model=None):
    """返回 (product_ids, views, matrix[n,dim])，供向量检索。"""
    model = model or config.MODEL_NAME
    conn = _conn()
    try:
        rows = conn.execute(
            "SELECT product_id, view, dim, vector FROM embeddings WHERE model=?",
            (model,)).fetchall()
    finally:
        conn.close()
    if not rows:
        return [], [], None
    dim = rows[0]["dim"]
    mat = np.zeros((len(rows), dim), dtype=np.float32)
    ids, views = [], []
    for i, r in enumerate(rows):
        if r["dim"] == dim:
            mat[i] = np.frombuffer(r["vector"], dtype=np.float32)
        ids.append(r["product_id"]); views.append(r["view"])
    return ids, views, mat


def stats():
    conn = _conn()
    try:
        q = lambda s: conn.execute(s).fetchone()[0]
        return {
            "images": q("SELECT COUNT(*) FROM products"),
            "spu_or_sku": q("SELECT COUNT(DISTINCT COALESCE(NULLIF(spu,''),sku)) FROM products"),
            "embeddings": q("SELECT COUNT(*) FROM embeddings"),
            "feedback": q("SELECT COUNT(*) FROM feedback"),
        }
    finally:
        conn.close()


def add_feedback(query_name, sku, spu, score, is_duplicate, reviewer=""):
    with _lock:
        conn = _conn()
        conn.execute(
            "INSERT INTO feedback(query_name,sku,spu,score,is_duplicate,reviewer)"
            " VALUES(?,?,?,?,?,?)",
            (query_name, sku, spu, score, int(bool(is_duplicate)), reviewer))
        conn.commit(); conn.close()


def list_feedback(limit=1000):
    conn = _conn()
    try:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM feedback ORDER BY id DESC LIMIT ?", (limit,))]
    finally:
        conn.close()
