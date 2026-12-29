# 商品图片查重（企业版 v2）

面向几千 SPU / 几万 SKU 规模的选品查重：新品图丢进来，判断是否与已有款重复。
**同款换角度、换背景、换场景、换模特图**是本版的核心优化目标。

## 识别原理（四层）

1. **前景分割 + 多视图**：每张图用 GrabCut 分割产品本体，生成原图 / 前景裁剪 / 背景置白三个视图，
   背景和场景干扰先被削掉一层。
2. **DINOv2 语义向量召回**（默认 ViT-Base，ONNX Runtime，CPU/GPU 均可，无需 PyTorch）：
   自监督视觉特征做实例级检索，同款不同拍法向量依然接近；每个 SPU 的多张图、多视图取最优匹配。
3. **局部特征复核**：对候选款做 ORB 局部纹理匹配，同款的图案、logo、结构细节能对上，
   降低“同类不同款”的误报。
4. **哈希 + 颜色 + 标题融合**：同图/近似图秒判，标题作辅助信号。

最终输出 0–1 分数与三档判断：≥90% 高度疑似重复，78%–90% 疑似（人工确认），
62%–78% 较相似（人工看一眼），<62% 未发现明显重复。
**中间档必须人工复核**——任何算法都做不到 100%，企业级做法是高分自动拦、低分自动放、中间进复核队列。

## 部署

### Docker（推荐，组内共用一台机器/服务器）

```bash
# 改 docker-compose.yml 里的 DEDUP_API_KEY
docker compose up -d --build     # 构建时自动下载 DINOv2 模型，之后可离线
# 打开 http://服务器IP:8765
```

### 本机直接跑

```bash
pip install -r requirements.txt
python cli.py download-model     # 首次下载语义模型（约 90MB 量化版）
python cli.py serve              # http://127.0.0.1:8765
```

机器较弱可设 `DEDUP_MODEL=dinov2-small`（更快，精度略降）；
有 NVIDIA 显卡时装 `onnxruntime-gpu` 会自动走 CUDA，批量建库快很多。

## 建库与使用

- **导入**：网页上传 CSV / Excel（SKU、SPU、标题、图片链接，中英文列名自动识别），
  或扫描图片文件夹（文件名即 SKU）。**每个 SPU 建议至少主图 + 1–2 张副图/场景图**，
  图越多、角度越全，换角度识别越稳。五六千 SPU 全量建库在普通 CPU 上约几十分钟量级（一次性）。
- **查重**：单张拖拽/粘贴、批量多图、导出 CSV。结果里点“确认重复 / 不是重复”会记入反馈。
- **库内查重**：一键扫描已有库里互相重复的款，清理历史重复上架。
- **校准**：积累复核反馈后点“校准分数线”，按你们类目的真实分布给出建议阈值，
  再把阈值写回 `docker-compose.yml` 的环境变量。
- **API 对接**：`POST /api/query`（图片 base64）、`POST /api/query/upload`（文件上传）、
  `POST /api/import/file`、`GET /api/duplicates`、`GET /health`，自研系统可直接调用；
  设了 `DEDUP_API_KEY` 后请求头带 `X-API-Key`。接口文档在 `/docs`。

## 运维要点

- 数据在 `data/`（SQLite + 图片），模型在 `models/`，**定期备份 data 目录**即可。
- 审计日志记录导入与查询；反馈数据可导出 CSV。
- 增量导入自动去重（同 SKU + 同图片链接不重复入库），新款选定后记得把图补进库，
  库越全查重越准。
- 规模再涨一个量级（几十万图）时，把向量检索换成 pgvector/Milvus，引擎接口不用改。

## 上线前校准（重要）

默认分数线是通用经验值。正式给组里用之前，务必用真实数据校准一次：
先导 300–500 个 SPU 样本，再挑 20 对已知重复（换角度/换背景的同款）和
20 对已知不重复（同类目长得像的不同款）跑一遍，看分数分布定分数线。
如果换场景同款分数仍偏低，优先给每个 SPU 补场景图/副图，其次再调
`DEDUP_DINO_CENTER`（默认 0.74，调低更敏感、误报更多）。

## 命令行

```bash
python cli.py import products.xlsx
python cli.py index-folder ./images
python cli.py query new.jpg --title "新品标题"
python cli.py batch ./new_products --out 查重结果.csv
python cli.py duplicates --threshold 0.78
python cli.py stats
```
