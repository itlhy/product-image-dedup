"""FastAPI 服务：网页界面 + REST API（可对接自研系统/领星二次开发）。

鉴权：设置环境变量 DEDUP_API_KEY 后，所有 /api 接口需带 X-API-Key 头。
"""
import base64
import csv
import io
import logging

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from . import config, store
from .engine import Engine
from .features import load_image

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = FastAPI(title="商品图片查重（企业版）", version="2.0.0")
engine = Engine()


def check_key(x_api_key: str = Header(default="")):
    if config.API_KEY and x_api_key != config.API_KEY:
        raise HTTPException(401, "API Key 不正确")


class QueryIn(BaseModel):
    image_base64: str
    title: str = ""
    topk: int = 20


class FolderIn(BaseModel):
    path: str


class FeedbackIn(BaseModel):
    query_name: str = ""
    sku: str
    spu: str = ""
    score: float
    is_duplicate: bool
    reviewer: str = ""


@app.get("/health")
def health():
    return {"ok": True, "model": engine.embedder.status(), **store.stats()}


@app.get("/api/stats")
def stats(x_api_key: str = Header(default="")):
    check_key(x_api_key)
    return {**store.stats(), "model": engine.embedder.status(),
            "thresholds": {"high": config.THRESH_HIGH,
                           "suspect": config.THRESH_SUSPECT,
                           "review": config.THRESH_REVIEW}}


@app.post("/api/query")
def query(body: QueryIn, x_api_key: str = Header(default="")):
    check_key(x_api_key)
    data = body.image_base64.split(",", 1)[-1]
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024 * 1.4:
        raise HTTPException(413, "图片过大")
    img = load_image(base64.b64decode(data))
    results = engine.query(img, title=body.title, topk=body.topk)
    store.audit("query", f"top={results[0]['score'] if results else '-'}")
    return {"results": results}


@app.post("/api/query/upload")
async def query_upload(file: UploadFile = File(...), title: str = "",
                       x_api_key: str = Header(default="")):
    check_key(x_api_key)
    img = load_image(await file.read())
    return {"results": engine.query(img, title=title)}


@app.post("/api/import/file")
async def import_file(file: UploadFile = File(...),
                      x_api_key: str = Header(default="")):
    check_key(x_api_key)
    data = await file.read()
    name = (file.filename or "").lower()
    if name.endswith(".xlsx"):
        result = engine.import_xlsx_bytes(data)
    else:
        result = engine.import_csv_text(data.decode("utf-8-sig", errors="ignore"))
    return result


@app.post("/api/import/folder")
def import_folder(body: FolderIn, x_api_key: str = Header(default="")):
    check_key(x_api_key)
    return engine.index_folder(body.path)


@app.get("/api/duplicates")
def duplicates(threshold: float = 0.78, x_api_key: str = Header(default="")):
    check_key(x_api_key)
    return engine.internal_duplicates(threshold=threshold)


@app.post("/api/feedback")
def feedback(body: FeedbackIn, x_api_key: str = Header(default="")):
    check_key(x_api_key)
    store.add_feedback(body.query_name, body.sku, body.spu, body.score,
                       body.is_duplicate, body.reviewer)
    return {"ok": True}


@app.get("/api/calibrate")
def calibrate(x_api_key: str = Header(default="")):
    check_key(x_api_key)
    labeled = [{"score": r["score"], "is_duplicate": bool(r["is_duplicate"])}
               for r in store.list_feedback()]
    return engine.calibrate(labeled)


@app.get("/api/feedback/export")
def feedback_export(x_api_key: str = Header(default="")):
    check_key(x_api_key)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["query_name", "sku", "spu", "score", "is_duplicate", "reviewer", "created_at"])
    for r in store.list_feedback():
        w.writerow([r["query_name"], r["sku"], r["spu"], r["score"],
                    r["is_duplicate"], r["reviewer"], r["created_at"]])
    return PlainTextResponse("\ufeff" + buf.getvalue(), media_type="text/csv")


@app.get("/thumb/{name}")
def thumb(name: str):
    from pathlib import Path
    p = config.DATA_DIR / "thumbs" / Path(name).name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg")


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML


HTML = r"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>商品图片查重（企业版）</title>
<style>
body{font-family:system-ui,"Microsoft YaHei",sans-serif;margin:0;background:#f5f6f8;color:#222}
.wrap{max-width:1150px;margin:0 auto;padding:20px}
.card{background:#fff;border-radius:12px;padding:18px;margin-bottom:16px;box-shadow:0 1px 4px rgba(0,0,0,.06)}
h1{font-size:22px}h2{font-size:16px;margin:0 0 12px}
button{background:#ff6a00;color:#fff;border:0;border-radius:8px;padding:9px 18px;cursor:pointer}
button.ghost{background:#fff;color:#333;border:1px solid #ddd;padding:5px 12px}
input[type=text]{padding:9px;border:1px solid #ddd;border-radius:8px;width:340px;max-width:90%}
.drop{border:2px dashed #bbb;border-radius:12px;padding:34px;text-align:center;color:#666;cursor:pointer}
.drop.over{border-color:#ff6a00;background:#fff4ec}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:14px;margin-top:14px}
.item{border:1px solid #eee;border-radius:10px;overflow:hidden}
.item img{width:100%;height:180px;object-fit:contain;background:#fafafa}
.meta{padding:9px;font-size:12px;line-height:1.6;word-break:break-all}
.score{font-size:20px;font-weight:700}
.red{color:#d92d20}.orange{color:#dc6803}.yellow{color:#b54708}.green{color:#067647}
.tag{display:inline-block;padding:1px 7px;border-radius:99px;background:#f2f4f7}
#preview{max-width:220px;max-height:220px;border-radius:10px;margin-top:10px}
.small{color:#888;font-size:12px}
</style></head><body><div class="wrap">
<h1>商品图片查重（企业版）</h1>
<div class="card"><h2>产品库</h2><div id="stats">加载中…</div>
<p class="small">导入 CSV / Excel（SKU、SPU、标题、图片链接），可从领星、WPS 多维表格、自研系统导出。</p>
<input type="file" id="impFile" accept=".csv,.xlsx"> <button onclick="importFile()">导入建库</button>
<p class="small">或扫描服务器本机图片文件夹（文件名即 SKU）：</p>
<input type="text" id="folder" placeholder="/data/images"> <button onclick="importFolder()">扫描建库</button>
<div id="impMsg" class="small"></div></div>

<div class="card"><h2>新品查重</h2>
<div class="drop" id="drop">点击选择、拖拽新品图片到这里，或 Ctrl+V 粘贴截图</div>
<input type="file" id="qFile" accept="image/*" hidden>
<img id="preview" hidden>
<p><input type="text" id="qTitle" placeholder="可选：新品标题">
<button id="qBtn" onclick="doQuery()" disabled>开始查重</button></p>
<div id="qMsg"></div><div class="grid" id="results"></div></div>

<div class="card"><h2>批量查重</h2>
<input type="file" id="batchFiles" accept="image/*" multiple>
<button onclick="doBatch()">批量查重</button>
<button onclick="exportCsv()" id="expBtn" disabled>导出结果 CSV</button>
<div id="batchMsg"></div><div class="grid" id="batchResults"></div></div>

<div class="card"><h2>库内查重与校准</h2>
<button onclick="dupScan()">扫描库内重复款</button>
<button onclick="calibrate()">用复核反馈校准分数线</button>
<div id="dupMsg" class="small" style="white-space:pre-wrap;margin-top:10px"></div></div>
</div>
<script>
let queryData=null,batchRows=[],lastName='';
const $=id=>document.getElementById(id);
const key=()=>localStorage.getItem('dedup_key')||'';
async function api(path,body){const r=await fetch(path,{method:'POST',
 headers:{'Content-Type':'application/json','X-API-Key':key()},
 body:JSON.stringify(body||{})});if(r.status===401){const k=prompt('请输入 API Key');
 if(k){localStorage.setItem('dedup_key',k);return api(path,body)}}return r.json()}
async function refresh(){const s=await (await fetch('/api/stats',{headers:{'X-API-Key':key()}})).json();
 $('stats').innerHTML=`已入库图片 <b>${s.images}</b> 张，SPU/SKU <b>${s.spu_or_sku}</b> 个，语义向量 <b>${s.embeddings}</b> 条，模型 <b>${s.model.model}</b>${s.model.available?'':'（未就绪，当前为降级模式）'}`}
refresh();
function readFile(f){return new Promise(res=>{const r=new FileReader();r.onload=()=>res(r.result);r.readAsDataURL(f)})}
async function importFile(){const f=$('impFile').files[0];if(!f)return alert('先选文件');
 $('impMsg').textContent='导入中…';
 const fd=new FormData();fd.append('file',f);
 const r=await (await fetch('/api/import/file',{method:'POST',headers:{'X-API-Key':key()},body:fd})).json();
 $('impMsg').textContent=`新增 ${r.added}，跳过 ${r.skipped}，失败 ${r.failed}`+(r.errors?.length?'；'+r.errors.join('；'):'');refresh()}
async function importFolder(){$('impMsg').textContent='扫描建库中…';
 const r=await api('/api/import/folder',{path:$('folder').value});
 $('impMsg').textContent=`找到 ${r.found} 张，新增 ${r.added}，跳过 ${r.skipped}，失败 ${r.failed}`;refresh()}
const drop=$('drop');drop.onclick=()=>$('qFile').click();
$('qFile').onchange=e=>setQuery(e.target.files[0]);
drop.ondragover=e=>{e.preventDefault();drop.classList.add('over')};
drop.ondragleave=()=>drop.classList.remove('over');
drop.ondrop=e=>{e.preventDefault();drop.classList.remove('over');setQuery(e.dataTransfer.files[0])};
document.onpaste=e=>{const f=[...e.clipboardData.files][0];if(f)setQuery(f)};
async function setQuery(f){if(!f)return;lastName=f.name;queryData=await readFile(f);
 $('preview').src=queryData;$('preview').hidden=false;$('qBtn').disabled=false}
function cls(s){return s>=.90?'red':s>=.78?'orange':s>=.62?'yellow':'green'}
function card(r){const d=r.detail||{};return `<div class="item"><img src="/thumb/${r.thumb}">
<div class="meta"><span class="score ${cls(r.score)}">${(r.score*100).toFixed(1)}%</span>
<span class="tag">${r.verdict}</span><br>SKU：${r.sku}<br>SPU：${r.spu||'-'}<br>${r.title||''}
<br><span class="small">${d.dino_cos!=null?'语义余弦 '+d.dino_cos+' · ':''}哈希 ${(d.classic*100).toFixed(0)}% · 局部匹配 ${(d.orb*100).toFixed(0)}%${d.title!=null?' · 标题 '+(d.title*100).toFixed(0)+'%':''}</span>
<br><button class="ghost" onclick="feedback('${r.sku}','${r.spu||''}',${r.score},true)">确认重复</button>
<button class="ghost" onclick="feedback('${r.sku}','${r.spu||''}',${r.score},false)">不是重复</button>
</div></div>`}
async function feedback(sku,spu,score,isDup){await api('/api/feedback',
 {query_name:lastName,sku,spu,score,is_duplicate:isDup});
 alert('已记录复核结果，积累后可用于校准分数线')}
async function doQuery(){$('qMsg').textContent='查重中…';
 const r=await api('/api/query',{image_base64:queryData,title:$('qTitle').value});
 if(!r.results.length){$('qMsg').textContent='产品库为空，先导入已有产品。';return}
 const t=r.results[0];
 $('qMsg').innerHTML=`最高相似度 <b class="${cls(t.score)}">${(t.score*100).toFixed(1)}%</b>，${t.verdict}。请对结果点“确认重复/不是重复”，系统会用反馈校准。`;
 $('results').innerHTML=r.results.map(card).join('')}
async function doBatch(){const files=[...$('batchFiles').files];if(!files.length)return alert('先选图片');
 batchRows=[];$('batchResults').innerHTML='';
 for(let i=0;i<files.length;i++){$('batchMsg').textContent=`查重中 ${i+1}/${files.length}`;
  const data=await readFile(files[i]);lastName=files[i].name;
  const r=await api('/api/query',{image_base64:data,topk:3});
  const t=r.results[0]||{score:0,sku:'',spu:'',title:'',verdict:'库为空'};
  batchRows.push({file:files[i].name,...t});
  if(r.results[0])$('batchResults').innerHTML+=card({...t,title:files[i].name+' → '+(t.title||t.sku)})}
 $('batchMsg').textContent=`完成 ${files.length} 张，疑似重复（≥78%）${batchRows.filter(x=>x.score>=.78).length} 张。`;
 $('expBtn').disabled=false}
function exportCsv(){const head='新品图片,最高相似度,判断,疑似重复SKU,疑似重复SPU,疑似重复标题\n';
 const body=batchRows.map(r=>[r.file,(r.score*100).toFixed(1)+'%',r.verdict,r.sku,r.spu,
 '"'+(r.title||'').replaceAll('"','""')+'"'].join(',')).join('\n');
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob(['\ufeff'+head+body],{type:'text/csv'}));
 a.download='查重结果.csv';a.click()}
async function dupScan(){$('dupMsg').textContent='扫描中…';
 const r=await (await fetch('/api/duplicates',{headers:{'X-API-Key':key()}})).json();
 $('dupMsg').textContent=r.note||`共 ${r.total_spu} 款，发现疑似重复组 ${r.duplicate_groups} 组：\n`+
  r.groups.slice(0,30).map(g=>g.map(x=>x.spu||x.sku).join('  ≈  ')).join('\n')}
async function calibrate(){const r=await (await fetch('/api/calibrate',{headers:{'X-API-Key':key()}})).json();
 $('dupMsg').textContent=r.error?('暂无复核反馈，先在查重结果里点确认/否定。'):
 `基于 ${r.samples} 条复核反馈，建议分数线：${r.suggested_threshold}`;}
</script></body></html>"""
