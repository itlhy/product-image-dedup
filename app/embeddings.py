"""语义向量模型（ONNX Runtime，CPU/GPU 均可，无需 PyTorch）。

默认 DINOv2-Base：自监督视觉特征，对同款换角度/换背景/换场景的
实例级检索明显强于 CLIP；CLIP 作为可选备选。
模型首次使用时自动下载到 models/ 目录，之后可完全离线运行。
"""
import logging
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from . import config

log = logging.getLogger("dedup.embeddings")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def download_model(name=None) -> Path:
    name = name or config.MODEL_NAME
    spec = config.MODEL_SPECS[name]
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    local = config.MODEL_DIR / f"{name}.onnx"
    if local.exists() and local.stat().st_size > 1_000_000:
        return local
    from huggingface_hub import hf_hub_download
    log.info("下载模型 %s (%s) ...", name, spec["repo"])
    path = hf_hub_download(spec["repo"], spec["file"],
                           local_dir=str(config.MODEL_DIR / name))
    data = Path(path).read_bytes()
    local.write_bytes(data)
    log.info("模型已保存到 %s (%.0f MB)", local, len(data) / 1e6)
    return local


class Embedder:
    def __init__(self, name=None):
        self.name = name or config.MODEL_NAME
        self.session = None
        self._lock = threading.Lock()
        self.available = self.name in config.MODEL_SPECS
        self.error = ""

    def _ensure(self):
        if self.session is not None or not self.available:
            return
        with self._lock:
            if self.session is not None:
                return
            try:
                import onnxruntime as ort
                path = download_model(self.name)
                providers = []
                if "CUDAExecutionProvider" in ort.get_available_providers():
                    providers.append("CUDAExecutionProvider")
                providers.append("CPUExecutionProvider")
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.session = ort.InferenceSession(str(path), sess_options=opts,
                                                    providers=providers)
                self.input_name = self.session.get_inputs()[0].name
                log.info("模型 %s 已加载，providers=%s", self.name,
                         self.session.get_providers())
            except Exception as e:  # 模型不可用时降级为哈希算法，不中断服务
                self.available = False
                self.error = str(e)
                log.exception("语义模型加载失败，降级为哈希算法")

    def _preprocess(self, img: Image.Image) -> np.ndarray:
        kind = config.MODEL_SPECS[self.name]["kind"]
        # 短边缩到 256 后中心裁剪 224，保留产品主体
        w, h = img.size
        scale = 256 / min(w, h)
        img = img.resize((max(224, int(w * scale)), max(224, int(h * scale))),
                         Image.LANCZOS)
        w, h = img.size
        img = img.crop(((w - 224) // 2, (h - 224) // 2,
                        (w - 224) // 2 + 224, (h - 224) // 2 + 224))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        mean, std = (CLIP_MEAN, CLIP_STD) if kind == "clip" else (IMAGENET_MEAN, IMAGENET_STD)
        arr = (arr - mean) / std
        return arr.transpose(2, 0, 1)

    def embed(self, images) -> np.ndarray | None:
        """批量提取 L2 归一化向量，返回 (n, dim) 或 None（模型不可用）。"""
        self._ensure()
        if not self.available or self.session is None:
            return None
        # 分批推理，避免大批量建库时内存峰值过高
        if len(images) > 32:
            parts = [self.embed(images[i:i + 32]) for i in range(0, len(images), 32)]
            return np.concatenate(parts, axis=0)
        batch = np.stack([self._preprocess(im) for im in images]).astype(np.float32)
        outputs = self.session.run(None, {self.input_name: batch})
        # DINOv2: last_hidden_state (n, tokens, dim)，取 CLS；CLIP: image_embeds (n, dim)
        out = None
        for o in outputs:
            o = np.asarray(o, dtype=np.float64)
            if o.ndim == 3:
                out = o[:, 0, :]
                break
            if o.ndim == 2 and (out is None or o.shape[1] > out.shape[1]):
                out = o
        if out is None:
            return None
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return (out / np.maximum(norms, 1e-9)).astype(np.float32)

    def status(self):
        return {"model": self.name, "available": self.available,
                "loaded": self.session is not None, "error": self.error}
