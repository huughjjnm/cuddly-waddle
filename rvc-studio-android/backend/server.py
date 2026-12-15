#!/usr/bin/env python3
"""RVC Studio local backend. Standard-library HTTP/task layer for Termux."""
from __future__ import annotations
import json, os, re, shlex, shutil, subprocess, threading, time, uuid, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, unquote, parse_qs, quote

ROOT = Path(os.environ.get("RVC_STUDIO_HOME", str(Path.home() / "RVCStudio"))).expanduser().resolve()
MODELS, INPUTS, OUTPUTS, DATASETS = (ROOT/"models", ROOT/"input", ROOT/"outputs", ROOT/"datasets")
for d in (MODELS, INPUTS, OUTPUTS, DATASETS): d.mkdir(parents=True, exist_ok=True)
HOST, PORT = os.environ.get("RVC_STUDIO_HOST","127.0.0.1"), int(os.environ.get("RVC_STUDIO_PORT","7860"))
MAX_UPLOAD = int(os.environ.get("RVC_MAX_UPLOAD_MB","2048")) * 1024 * 1024
tasks, lock = {}, threading.RLock()
pool = ThreadPoolExecutor(max_workers=max(1,int(os.environ.get("RVC_WORKERS","1"))))

def safe_name(value):
    name=Path(unquote(str(value))).name
    if not name or name in (".","..") or not re.fullmatch(r"[\w][\w. ()-]{0,180}",name):
        raise ValueError("文件名包含不支持的字符")
    return name

def inside(path,parent):
    resolved=path.resolve()
    if parent.resolve() not in resolved.parents: raise ValueError("路径超出允许的工作目录")
    return resolved

def run_command(command,args):
    if not command.strip(): raise RuntimeError("对应引擎尚未安装或未配置。请查看 backend/README-TERMUX.md。")
    proc=subprocess.run(shlex.split(command)+args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                        text=True,errors="replace")
    if proc.returncode: raise RuntimeError((proc.stdout or "引擎执行失败")[-12000:])
    return proc.stdout[-12000:]

def update_task(tid,**values):
    with lock:
        if tid in tasks: tasks[tid].update(values,updated_at=time.time())

def execute_task(tid,fn,payload):
    update_task(tid,status="running",progress=1,message="正在启动")
    try: update_task(tid,status="completed",progress=100,message="完成",result=fn(payload,tid))
    except Exception as e: update_task(tid,status="failed",progress=0,message="任务失败",error=str(e))

def new_task(kind,payload,fn):
    tid=uuid.uuid4().hex[:12]
    item={"id":tid,"type":kind,"status":"queued","progress":0,"created_at":time.time(),
          "updated_at":time.time(),"message":"等待执行","result":None,"error":None}
    with lock: tasks[tid]=item
    pool.submit(execute_task,tid,fn,payload)
    return item.copy()

def models_list():
    rows=[]
    for p in sorted(MODELS.glob("*.pth")):
        idx=MODELS/(p.stem+".index")
        rows.append({"name":p.stem,"weight":p.name,"weight_bytes":p.stat().st_size,
                     "index":idx.name if idx.is_file() else None,"index_bytes":idx.stat().st_size if idx.is_file() else 0})
    return rows

def convert(data,tid):
    inp=inside(INPUTS/safe_name(data.get("input","")),INPUTS)
    if not inp.is_file(): raise FileNotFoundError("找不到输入音频，请先上传")
    name=safe_name(data.get("model",""))
    if name.lower().endswith(".pth"): name=Path(name).stem
    weight=inside(MODELS/(name+".pth"),MODELS)
    if not weight.is_file(): raise FileNotFoundError("找不到对应的 .pth 音色模型")
    idx=MODELS/(name+".index"); out=OUTPUTS/f"{inp.stem}_{name}_{tid}.wav"
    args=["--input",str(inp),"--model",str(weight),"--pitch",str(int(data.get("pitch",0))),"--output",str(out)]
    if idx.is_file(): args += ["--index",str(idx)]
    update_task(tid,progress=5,message="正在调用 RVC 推理引擎")
    custom=os.environ.get("RVC_INFER_COMMAND","").strip()
    if custom:
        log=run_command(custom,args)
    else:
        project=Path(os.environ.get("RVC_PROJECT_ROOT","")).expanduser()
        cli=project/"infer"/"cli.py"
        if not cli.is_file():
            raise RuntimeError("没有找到官方 RVC CLI。请设置 RVC_PROJECT_ROOT 指向 RVC-Project/Retrieval-based-Voice-Conversion-WebUI，并配置兼容的 Python 环境。")
        argv=shlex.split(os.environ.get("RVC_PYTHON","python"))+[str(cli),"--model",str(weight),
             "--input",str(inp),"--output",str(out),"--pitch",str(int(data.get("pitch",0))),
             "--f0-method",str(data.get("f0_method","rmvpe")),"--index-rate",str(max(0.0,min(1.0,float(data.get("index_rate",0.75 if idx.is_file() else 0))))), "--resample-sr",str(max(0,int(data.get("resample_sr",0)))), "--rms-mix-rate",str(max(0.0,min(1.0,float(data.get("rms_mix_rate",1.0))))), "--protect",str(max(0.0,min(0.5,float(data.get("protect",0.33)))))]
        if idx.is_file(): argv += ["--index",str(idx)]
        proc=subprocess.run(argv,cwd=str(project),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                            text=True,errors="replace")
        log=proc.stdout[-12000:]
        if proc.returncode: raise RuntimeError(log or "RVC 推理失败")
    if not out.is_file(): raise RuntimeError("推理命令结束但没有输出文件。请检查 RVC CLI 参数和日志。\\n"+log)
    return {"output":str(out),"filename":out.name,"bytes":out.stat().st_size,"log":log}

def separate(data,tid):
    inp=inside(INPUTS/safe_name(data.get("input","")),INPUTS)
    if not inp.is_file(): raise FileNotFoundError("找不到输入音频")
    outdir=OUTPUTS/("separate_"+tid); outdir.mkdir(parents=True,exist_ok=True)
    update_task(tid,progress=5,message="正在运行 Demucs")
    log=run_command(os.environ.get("DEMUCS_COMMAND","python -m demucs"),
       ["-n",data.get("model","htdemucs"),"--two-stems=vocals","-o",str(outdir),str(inp)])
    files=[str(p) for p in outdir.rglob("*.wav")]
    if not files: raise RuntimeError("Demucs 未生成 WAV 文件。\\n"+log)
    return {"files":files,"log":log}

def train(data,tid):
    dataset=safe_name(data.get("dataset","")); folder=inside(DATASETS/dataset,DATASETS)
    if not folder.is_dir() or not any(folder.iterdir()): raise ValueError("训练数据集不存在或为空")
    name=safe_name(data.get("name","rvc_voice"))
    update_task(tid,progress=2,message="正在准备 RVC 数据集与训练流程")
    custom=os.environ.get("RVC_TRAIN_COMMAND","").strip()
    epochs=max(1,min(200,int(data.get("epochs",20))))
    if custom:
        log=run_command(custom,["--dataset",str(folder),"--name",name,"--epochs",str(epochs)])
    else:
        project=Path(os.environ.get("RVC_PROJECT_ROOT","")).expanduser()
        adapter=Path(__file__).with_name("rvc_train_adapter.py")
        if not (project/"train"/"train.py").is_file() or not adapter.is_file():
            raise RuntimeError("没有配置官方 RVC 训练环境。请设置 RVC_PROJECT_ROOT，并安装官方 RVC 训练依赖。")
        argv=shlex.split(os.environ.get("RVC_PYTHON","python"))+[str(adapter),"--project",str(project),
             "--dataset",str(folder),"--name",name,"--epochs",str(epochs),"--output-models",str(MODELS)]
        proc=subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace")
        log=proc.stdout[-16000:]
        if proc.returncode: raise RuntimeError(log or "RVC 训练失败")
    return {"name":name,"log":log,"model":str(MODELS/(name+".pth")),
            "index":str(MODELS/(name+".index")) if (MODELS/(name+".index")).is_file() else None}

def audio_tool(data,tid):
    inp=inside(INPUTS/safe_name(data.get("input","")),INPUTS)
    if not inp.is_file(): raise FileNotFoundError("找不到输入音频")
    ext=safe_name(data.get("format","wav")).lower()
    if ext not in ("wav","mp3","flac","ogg","m4a"): raise ValueError("不支持的输出格式")
    out=OUTPUTS/f"{inp.stem}_processed_{tid}.{ext}"; args=["-y","-i",str(inp)]
    if "start" in data: args += ["-ss",str(max(0,float(data["start"])))]
    if "duration" in data: args += ["-t",str(max(.1,float(data["duration"])))]
    if "gain" in data: args += ["-filter:a",f"volume={float(data['gain'])}dB"]
    log=run_command(os.environ.get("FFMPEG_COMMAND","ffmpeg"),args+[str(out)])
    if not out.is_file(): raise RuntimeError("FFmpeg 未生成输出文件。\\n"+log)
    return {"output":str(out),"filename":out.name,"bytes":out.stat().st_size,"log":log}

class Handler(BaseHTTPRequestHandler):
    server_version="RVCStudioBackend/0.3"
    def log_message(self,fmt,*args): print("[http]",fmt%args)
    def send_json(self,status,data):
        body=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status); self.send_header("Content-Type","application/json; charset=utf-8")
        self.send_header("Content-Length",str(len(body))); self.send_header("Access-Control-Allow-Origin","*")
        self.end_headers(); self.wfile.write(body)
    def read_json(self):
        n=int(self.headers.get("Content-Length","0"))
        if n<=0 or n>1024*1024: raise ValueError("JSON 请求体大小无效")
        return json.loads(self.rfile.read(n).decode())
    def do_OPTIONS(self):
        self.send_response(204); self.send_header("Access-Control-Allow-Origin","*")
        self.send_header("Access-Control-Allow-Headers","Content-Type")
        self.send_header("Access-Control-Allow-Methods","GET,POST,PUT,OPTIONS"); self.end_headers()
    def do_GET(self):
        path=urlparse(self.path).path.rstrip("/") or "/"
        if path=="/health":
            project=Path(os.environ.get("RVC_PROJECT_ROOT","")).expanduser()
            official_cli=(project/"infer"/"cli.py").is_file()
            infer=bool(os.environ.get("RVC_INFER_COMMAND","").strip()) or official_cli
            training_adapter=Path(__file__).with_name("rvc_train_adapter.py").is_file()
            training_assets=all((project/x).is_file() for x in ("train/train.py","configs/v1/40k.json",
                "assets/pretrained/f0G40k.pth","assets/pretrained/f0D40k.pth","assets/hubert_base/config.json"))
            training=bool(os.environ.get("RVC_TRAIN_COMMAND","").strip()) or (training_adapter and training_assets)
            self.send_json(200,{"ok":True,"service":"RVC Studio","version":"0.3.0","root":str(ROOT),
              "capabilities":{"model_management":True,"task_queue":True,"audio_tools":shutil.which("ffmpeg") is not None,
              "separation":shutil.which("demucs") is not None,"conversion_engine_configured":infer,
              "training_engine_configured":training,"model_download":True,"batch_conversion":True,"task_polling":True},
              "engine":"configured" if infer else "not_configured"})
        elif path=="/catalog":
            query=parse_qs(urlparse(self.path).query).get("q",["RVC"])[0].strip()
            if not query: return self.send_json(200,{"models":[]})
            request=urllib.request.Request("https://huggingface.co/api/models?search="+quote(query)+"&limit=20&sort=downloads&direction=-1",
                headers={"User-Agent":"RVC-Studio-Android/1.0"})
            with urllib.request.urlopen(request,timeout=25) as response: rows=json.loads(response.read().decode("utf-8"))
            self.send_json(200,{"models":[{"id":x.get("id",""),"downloads":x.get("downloads",0),"likes":x.get("likes",0),
                "pipeline_tag":x.get("pipeline_tag","")} for x in rows if x.get("id")]})
        elif path=="/models": self.send_json(200,{"models":models_list()})
        elif path=="/outputs":
            self.send_json(200,{"outputs":[{"name":p.name,"path":p.relative_to(OUTPUTS).as_posix(),"bytes":p.stat().st_size}
              for p in OUTPUTS.rglob("*") if p.is_file()]})
        elif path.startswith("/download/"):
            rel=unquote(path[len("/download/"):])
            target=inside(OUTPUTS/rel,OUTPUTS)
            if not target.is_file(): return self.send_json(404,{"error":"作品不存在"})
            size=target.stat().st_size
            self.send_response(200); self.send_header("Content-Type","application/octet-stream")
            self.send_header("Content-Length",str(size))
            self.send_header("Content-Disposition",f'attachment; filename="{target.name}"')
            self.end_headers()
            with open(target,"rb") as stream: shutil.copyfileobj(stream,self.wfile)
        elif path.startswith("/model-files/"):
            name=safe_name(path[len("/model-files/"):])
            target=inside(MODELS/name,MODELS)
            if not target.is_file(): return self.send_json(404,{"error":"模型文件不存在"})
            self.send_response(200); self.send_header("Content-Type","application/octet-stream")
            self.send_header("Content-Length",str(target.stat().st_size))
            self.end_headers()
            with open(target,"rb") as stream: shutil.copyfileobj(stream,self.wfile)
        elif path=="/tasks":
            with lock: values=list(tasks.values())
            self.send_json(200,{"tasks":values[-100:]})
        elif path.startswith("/tasks/"):
            tid=path.split("/",2)[2]
            with lock: item=tasks.get(tid)
            self.send_json(200 if item else 404,item or {"error":"任务不存在"})
        else: self.send_json(404,{"error":"接口不存在"})
    def do_PUT(self):
        try:
            parts=urlparse(self.path).path.strip("/").split("/")
            if len(parts)==3 and parts[0]=="files" and parts[1] in ("input","models"):
                kind,name=parts[1],safe_name(parts[2])
                folder={"input":INPUTS,"models":MODELS}[kind]
            elif len(parts)==4 and parts[0:2]==["files","datasets"]:
                kind="datasets"; dataset=safe_name(parts[2]); name=safe_name(parts[3])
                folder=inside(DATASETS/dataset,DATASETS); folder.mkdir(parents=True,exist_ok=True)
            else: return self.send_json(404,{"error":"上传路径无效"})
            n=int(self.headers.get("Content-Length","0"))
            if n<=0 or n>MAX_UPLOAD: return self.send_json(413,{"error":"文件大小超出限制"})
            target=inside(folder/name,folder); tmp=target.with_name(target.name+".uploading"); remaining=n
            with open(tmp,"wb") as f:
                while remaining:
                    chunk=self.rfile.read(min(1024*1024,remaining))
                    if not chunk: raise IOError("上传数据不完整")
                    f.write(chunk); remaining-=len(chunk)
            os.replace(tmp,target)
            self.send_json(201,{"ok":True,"name":name,"path":str(target),"bytes":target.stat().st_size})
        except Exception as e: self.send_json(400,{"error":str(e)})
    def do_POST(self):
        try:
            path=urlparse(self.path).path.rstrip("/"); data=self.read_json()
            if path=="/download-model":
                repo=str(data.get("repo_id","")).strip()
                if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",repo): raise ValueError("模型仓库 ID 格式无效")
                files=data.get("files",[])
                if not isinstance(files,list) or not files or len(files)>2: raise ValueError("请选择 .pth 和可选 .index 文件")
                downloaded=[]
                for filename in files:
                    filename=safe_name(filename)
                    if Path(filename).suffix.lower() not in (".pth",".index"): raise ValueError("仅允许下载 .pth / .index 模型文件")
                    target=inside(MODELS/filename,MODELS); tmp=target.with_name(target.name+".downloading")
                    url="https://huggingface.co/"+repo+"/resolve/main/"+quote(filename)
                    request=urllib.request.Request(url,headers={"User-Agent":"RVC-Studio-Android/1.0"})
                    total=0
                    with urllib.request.urlopen(request,timeout=45) as response, open(tmp,"wb") as output:
                        while True:
                            chunk=response.read(1024*1024)
                            if not chunk: break
                            total+=len(chunk)
                            if total>MAX_UPLOAD: raise ValueError("模型文件超过大小限制")
                            output.write(chunk)
                    if total==0: raise ValueError("下载到空模型文件")
                    os.replace(tmp,target); downloaded.append({"name":filename,"bytes":total})
                return self.send_json(200,{"downloaded":downloaded})
            routes={"/convert":("convert",convert),"/separate":("separate",separate),
                    "/train":("train",train),"/tools":("audio_tool",audio_tool)}
            if path=="/batch":
                items=data.get("items",[])
                if not isinstance(items,list) or len(items)>100: raise ValueError("批量任务最多 100 个文件")
                return self.send_json(202,{"tasks":[new_task("convert",{**x,"model":data.get("model"),"pitch":data.get("pitch",0)},convert) for x in items]})
            if path not in routes: return self.send_json(404,{"error":"接口不存在"})
            kind,fn=routes[path]; self.send_json(202,new_task(kind,data,fn))
        except Exception as e: self.send_json(400,{"error":str(e)})
    def do_DELETE(self):
        path=urlparse(self.path).path.rstrip("/")
        if path.startswith("/tasks/"):
            tid=path.split("/",2)[2]
            with lock:
                item=tasks.get(tid)
                if item and item["status"]=="queued": item.update(status="cancelled",message="已取消")
            return self.send_json(200,{"ok":True})
        if path.startswith("/models/"):
            try:
                stem=safe_name(path.split("/",2)[2])
                stem=Path(stem).stem
                removed=[]
                for suffix in (".pth",".index"):
                    target=inside(MODELS/(stem+suffix),MODELS)
                    if target.is_file(): target.unlink(); removed.append(target.name)
                return self.send_json(200,{"ok":True,"removed":removed})
            except Exception as e: return self.send_json(400,{"error":str(e)})
        self.send_json(404,{"error":"接口不存在"})

if __name__=="__main__":
    print(f"RVC Studio backend: http://{HOST}:{PORT} | data: {ROOT}")
    ThreadingHTTPServer((HOST,PORT),Handler).serve_forever()
