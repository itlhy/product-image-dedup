"""降级模式（无语义模型）下的引擎与 API 测试。
语义模型效果需在能下载模型的环境里用真实产品图校准，见 README。
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["DEDUP_MODEL"] = "none"
os.environ["DEDUP_DATA_DIR"] = tempfile.mkdtemp(prefix="dedup-test-")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageDraw, ImageEnhance  # noqa: E402
from app.engine import Engine  # noqa: E402


def product(shape, color, bg=(255, 255, 255), rotate=0, offset=(0, 0)):
    im = Image.new("RGB", (600, 600), bg)
    d = ImageDraw.Draw(im)
    ox, oy = offset
    if shape == "bag":
        d.rounded_rectangle([150 + ox, 180 + oy, 450 + ox, 500 + oy], 40,
                            fill=color, outline=(60, 60, 60), width=6)
        d.arc([220 + ox, 80 + oy, 380 + ox, 260 + oy], 180, 360,
              fill=(60, 60, 60), width=14)
        d.rectangle([150 + ox, 300 + oy, 450 + ox, 340 + oy], fill=(255, 255, 255))
    else:
        d.rounded_rectangle([240 + ox, 150 + oy, 360 + ox, 520 + oy], 30,
                            fill=color, outline=(60, 60, 60), width=6)
        d.rectangle([275 + ox, 90 + oy, 325 + ox, 150 + oy], fill=(40, 40, 40))
    if rotate:
        im = im.rotate(rotate, resample=Image.BILINEAR, fillcolor=bg)
    return im


def test_query_ranks_same_product_first():
    e = Engine()
    e.add_image(product("bag", (200, 40, 40)), sku="BAG001", spu="BAG", title="red bag")
    e.add_image(product("bottle", (40, 90, 200)), sku="BOT002", spu="BOT", title="blue bottle")
    # 同款：换背景、旋转、偏移、调亮
    q = product("bag", (200, 40, 40), bg=(210, 225, 240), rotate=8, offset=(25, -15))
    q = ImageEnhance.Brightness(q).enhance(1.08)
    results = e.query(q, topk=2)
    assert results[0]["sku"] == "BAG001"
    assert results[0]["score"] > results[1]["score"]


def test_calibrate():
    e = Engine()
    labeled = ([{"score": 0.95, "is_duplicate": True}] * 10 +
               [{"score": 0.40, "is_duplicate": False}] * 10)
    r = e.calibrate(labeled)
    assert 0.4 < r["suggested_threshold"] <= 0.95


def test_api_health_and_query():
    from fastapi.testclient import TestClient
    from app.server import app
    c = TestClient(app)
    assert c.get("/health").json()["ok"] is True
    import base64, io
    buf = io.BytesIO(); product("bag", (200, 40, 40)).save(buf, "JPEG")
    r = c.post("/api/query", json={
        "image_base64": base64.b64encode(buf.getvalue()).decode()})
    assert r.status_code == 200
    assert r.json()["results"][0]["sku"] == "BAG001"
