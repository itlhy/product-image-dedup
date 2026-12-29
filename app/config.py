import os
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DEDUP_DATA_DIR", BASE / "data"))
MODEL_DIR = Path(os.environ.get("DEDUP_MODEL_DIR", BASE / "models"))
# dinov2-base（默认，精度优先）/ dinov2-small（速度优先）/ clip / none（仅哈希降级模式）
MODEL_NAME = os.environ.get("DEDUP_MODEL", "dinov2-base")
API_KEY = os.environ.get("DEDUP_API_KEY", "")
# 分数线（可用校准工具按真实数据调整后写回环境变量）
THRESH_HIGH = float(os.environ.get("DEDUP_THRESH_HIGH", "0.90"))
THRESH_SUSPECT = float(os.environ.get("DEDUP_THRESH_SUSPECT", "0.78"))
THRESH_REVIEW = float(os.environ.get("DEDUP_THRESH_REVIEW", "0.62"))
MAX_UPLOAD_MB = int(os.environ.get("DEDUP_MAX_UPLOAD_MB", "25"))

MODEL_SPECS = {
    "dinov2-base": {
        "repo": "Xenova/dinov2-base",
        "file": "onnx/model_quantized.onnx",
        "kind": "dinov2",
        "dim": 768,
    },
    "dinov2-small": {
        "repo": "Xenova/dinov2-small",
        "file": "onnx/model_quantized.onnx",
        "kind": "dinov2",
        "dim": 384,
    },
    "clip": {
        "repo": "Xenova/clip-vit-base-patch32",
        "file": "onnx/vision_model_quantized.onnx",
        "kind": "clip",
        "dim": 512,
    },
}
