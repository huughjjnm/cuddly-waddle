#!/usr/bin/env python3
"""CPU-first adapter for the official RVC training pipeline."""
import argparse, os, shutil, subprocess, sys
from pathlib import Path

def run_step(label, argv, cwd, env):
    print("\n===== " + label + " =====", flush=True)
    proc = subprocess.run(argv, cwd=str(cwd), env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace")
    output = proc.stdout or ""
    print(output[-16000:], flush=True)
    if proc.returncode:
        raise RuntimeError(label + " failed with exit code " + str(proc.returncode))
    return output

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--project",required=True)
    p.add_argument("--dataset",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--output-models",required=True)
    a=p.parse_args()
    project=Path(a.project).expanduser().resolve()
    dataset=Path(a.dataset).expanduser().resolve()
    output=Path(a.output_models).expanduser().resolve()
    name=Path(a.name).name
    if not name or name in (".",".."): raise ValueError("invalid experiment name")
    if not (project/"infer"/"cli.py").is_file(): raise FileNotFoundError("RVC project root is invalid")
    if not dataset.is_dir() or not any(x.is_file() for x in dataset.rglob("*")):
        raise ValueError("training dataset is empty")
    py=sys.executable
    py_cmd=os.environ.get("RVC_PYTHON","").strip()
    if py_cmd:
        import shlex
        py_argv=shlex.split(py_cmd)
    else: py_argv=[py]
    env=os.environ.copy()
    exp=Path("logs")/name
    exp_abs=project/exp
    exp_abs.mkdir(parents=True,exist_ok=True)
    cfg=project/"configs"/"v1"/"40k.json"
    if not cfg.is_file(): raise FileNotFoundError("RVC v1/40k training config is missing")
    shutil.copy2(cfg,exp_abs/"config.json")
    pretrained_g=project/"assets"/"pretrained"/"f0G40k.pth"
    pretrained_d=project/"assets"/"pretrained"/"f0D40k.pth"
    hubert=project/"assets"/"hubert_base"/"config.json"
    missing=[str(x) for x in (pretrained_g,pretrained_d,hubert) if not x.is_file()]
    if missing: raise FileNotFoundError("Missing RVC training assets: " + ", ".join(missing))
    epochs=max(1,min(200,int(a.epochs)))
    workers=max(1,min(2,int(os.environ.get("RVC_TRAIN_WORKERS","1"))))
    run_step("Dataset slicing",py_argv+[str(project/"train"/"preprocess.py"),str(dataset),"40000",
             str(workers),str(exp),"True","3.7"],project,env)
    run_step("F0 extraction",py_argv+[str(project/"train"/"dataset"/"extract_f0.py"),
             "cpu",str(exp),str(workers),os.environ.get("RVC_TRAIN_F0_METHOD","pm")],project,env)
    run_step("HuBERT feature extraction",py_argv+[str(project/"train"/"dataset"/"extract_hubert_feature.py"),
             "cpu","1","0",str(exp),"v1","false"],project,env)
    gt=exp_abs/"0_gt_wavs"; feat=exp_abs/"3_feature256"
    f0=exp_abs/"2a_f0"; f0nsf=exp_abs/"2b-f0nsf"
    names={x.name.split(".")[0] for x in gt.glob("*.wav")}
    names &= {x.stem for x in feat.glob("*.npy")}
    names &= {x.name.split(".")[0] for x in f0.glob("*.npy")}
    names &= {x.name.split(".")[0] for x in f0nsf.glob("*.npy")}
    if not names: raise RuntimeError("No matching wav/HuBERT/F0 feature records were produced")
    lines=[]
    for stem in sorted(names):
        lines.append("|".join([str(gt/(stem+".wav")),str(feat/(stem+".npy")),
            str(f0/(stem+".wav.npy")),str(f0nsf/(stem+".wav.npy")),"0"]))
    (exp_abs/"filelist.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    run_step("RVC model training",py_argv+[str(project/"train"/"train.py"),
        "-e",name,"-sr","40k","-f0","1","-bs","1","-te",str(epochs),"-se","5",
        "-pg",str(pretrained_g),"-pd",str(pretrained_d),"-l","1","-c","0","-sw","1","-v","v1"],project,env)
    model=project/"assets"/"weights"/(name+".pth")
    if not model.is_file(): raise RuntimeError("RVC training ended but assets/weights/"+name+".pth was not created")
    output.mkdir(parents=True,exist_ok=True)
    shutil.copy2(model,output/(name+".pth"))
    index_log=""
    try:
        run_step("FAISS index training",py_argv+[str(project/"train"/"train_index.py"),
            name,"v1",str(project/"assets"/"indices"),"1","single"],project,env)
        indexes=sorted(list(exp_abs.glob("added*.index"))+list((project/"assets"/"indices").glob("added*.index")),key=lambda x:x.stat().st_mtime,reverse=True)
        if indexes: shutil.copy2(indexes[0],output/(name+".index"))
        else: index_log="No added index was generated; the .pth model is still usable without retrieval."
    except Exception as exc:
        index_log="Index stage did not complete: "+str(exc)
    print("MODEL_READY="+str(output/(name+".pth")),flush=True)
    if (output/(name+".index")).is_file(): print("INDEX_READY="+str(output/(name+".index")),flush=True)
    if index_log: print(index_log,flush=True)

if __name__=="__main__":
    try: main()
    except Exception as exc:
        print("TRAINING_ERROR: "+str(exc),file=sys.stderr,flush=True)
        sys.exit(1)
