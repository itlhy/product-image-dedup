#!/usr/bin/env python3
"""命令行入口：下载模型 / 启动服务 / 导入 / 查重 / 库内查重。"""
import argparse
import csv
from pathlib import Path

from app import config, store
from app.embeddings import download_model
from app.engine import Engine, IMG_EXTS
from app.features import load_image


def main():
    ap = argparse.ArgumentParser(description="商品图片查重（企业版）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download-model"); p.add_argument("--model", default=None)
    p = sub.add_parser("serve"); p.add_argument("--host", default="0.0.0.0"); p.add_argument("--port", type=int, default=8765)
    p = sub.add_parser("import"); p.add_argument("file")
    p = sub.add_parser("index-folder"); p.add_argument("folder")
    p = sub.add_parser("query"); p.add_argument("image"); p.add_argument("--title", default="")
    p = sub.add_parser("batch"); p.add_argument("folder"); p.add_argument("--out", default="查重结果.csv")
    p = sub.add_parser("duplicates"); p.add_argument("--threshold", type=float, default=0.78)
    sub.add_parser("stats")
    args = ap.parse_args()
    engine = Engine()

    if args.cmd == "download-model":
        print(download_model(args.model))
    elif args.cmd == "serve":
        import uvicorn
        uvicorn.run("app.server:app", host=args.host, port=args.port, workers=1)
    elif args.cmd == "import":
        path = Path(args.file)
        if path.suffix.lower() == ".xlsx":
            print(engine.import_xlsx_bytes(path.read_bytes()))
        else:
            print(engine.import_csv_text(path.read_text(encoding="utf-8-sig"),
                                         base_dir=str(path.parent)))
    elif args.cmd == "index-folder":
        print(engine.index_folder(args.folder))
    elif args.cmd == "query":
        for r in engine.query(load_image(args.image), title=args.title, topk=10):
            print(f"{r['score']*100:5.1f}%  {r['verdict']}  SKU={r['sku']} "
                  f"SPU={r['spu']} {r['title'] or ''}  {r['detail']}")
    elif args.cmd == "batch":
        files = [p for p in Path(args.folder).rglob("*") if p.suffix.lower() in IMG_EXTS]
        rows = []
        for i, f in enumerate(files, 1):
            top = engine.query(load_image(str(f)), topk=1)
            t = top[0] if top else {"score": 0, "verdict": "库为空", "sku": "", "spu": "", "title": ""}
            rows.append([f.name, f"{t['score']*100:.1f}%", t["verdict"], t["sku"], t["spu"], t["title"] or ""])
            print(f"[{i}/{len(files)}] {f.name} -> {t['score']*100:.1f}% {t['verdict']} {t['sku']}")
        with open(args.out, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["新品图片", "最高相似度", "判断", "疑似重复SKU", "疑似重复SPU", "疑似重复标题"])
            w.writerows(rows)
        print("结果已写入", args.out)
    elif args.cmd == "duplicates":
        r = engine.internal_duplicates(threshold=args.threshold)
        print(r.get("note") or f"共 {r['total_spu']} 款，疑似重复组 {r['duplicate_groups']} 组")
        for g in r.get("groups", [])[:50]:
            print("  ≈  ".join(x["spu"] or x["sku"] for x in g))
    elif args.cmd == "stats":
        print({**store.stats(), "model": engine.embedder.status(),
               "data_dir": str(config.DATA_DIR)})


if __name__ == "__main__":
    main()
