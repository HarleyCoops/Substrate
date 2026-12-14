"""Colab-side lifecycle. The notebook holds the only server process handle."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen
from urllib.error import URLError

from substrate_limits import REQUESTED, validate_context, ITERATIONS, SECONDS, validate_run

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
CACHE=Path("/content/substrate-v2")
REV="ad66863fd3b7f3236c0b7a0862412c9e00f78a6e"

def run(*cmd,cwd=HERE,env=None,timeout=None):
    # A real pipe is needed to surface child output in Jupyter.
    import threading
    cmd=list(map(str,cmd))
    with subprocess.Popen(cmd,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True,errors="replace",bufsize=1) as p:
        expired=threading.Event()
        def stop_worker():
            expired.set()
            p.kill()
        timer=threading.Timer(timeout,stop_worker) if timeout else None
        if timer:
            timer.start()
        try:
            for line in p.stdout:
                print(line,end="",flush=True)
            p.wait()
            if expired.is_set():
                raise TimeoutError(f"Task reached {timeout}s. Model server remains loaded. See budget.jsonl in the task folder.")
            if p.returncode:
                raise RuntimeError(f"{cmd[0]} exited {p.returncode}. See output above.")
        except BaseException:
            if p.poll() is None:
                p.kill()
            raise
        finally:
            if timer:
                timer.cancel()

def snapshot():
    return subprocess.check_output(["nvidia-smi","--query-gpu=name,utilization.gpu,memory.used,memory.total",
                                    "--format=csv"],text=True).strip()

def fresh():
    import shutil
    if shutil.disk_usage("/content").free < 28*2**30:
        raise RuntimeError("Fresh build needs 28 GiB of free disk")
    arch=subprocess.check_output(["nvidia-smi","--query-gpu=compute_cap","--format=csv,noheader"],
                                 text=True).splitlines()[0].strip().replace(".","")
    run(sys.executable,"-m","pip","install","-q","huggingface_hub","sentencepiece","pyyaml","tqdm","xxhash")
    run("bash","build.sh",cwd=BASE,env=dict(os.environ,GPU_ARCH=arch))
    from huggingface_hub import hf_hub_download
    model=hf_hub_download("bartowski/Inkling-2-Mini-GGUF","Inkling-2-Mini-Q4_K_M.gguf",revision=REV)
    work=Path((BASE/"build-path").read_text().strip())
    run(sys.executable,"layout.py",model,cwd=BASE,env=dict(os.environ,PYTHONPATH=str(work/"gguf-py")))
    run(sys.executable,"run.py",model,cwd=BASE)
    if "MINI_DISPATCH situ 1152x8" not in (BASE/"candidate.log").read_text(errors="replace"):
        raise RuntimeError("Missing custom kernel dispatch")
    return BASE/"candidate",Path(model)

def reuse(engine,model,folder):
    if engine not in ("reference","candidate"):
        raise ValueError("Run V1 verification first")
    binary=Path(folder).resolve()/engine
    model=Path(model).resolve()
    if not binary.is_file() or not model.is_file():
        raise FileNotFoundError("Cannot find the V1 engine or weights in this runtime")
    print("Reusing V1",binary,model,flush=True)
    report=binary.parent/"benchmark.json"
    if report.exists():
        try:
            for row in json.loads(report.read_text())["runs"]:
                print("Prior benchmark",row["arm"],"dispatch",row["dispatch"],"offload",row["offload"])
        except (KeyError,ValueError,TypeError):
            print("Prior benchmark report incomplete")
    return binary,model

class Station:
    def __init__(self,binary,model,cache=CACHE):
        self.binary,self.model=Path(binary),Path(model)
        self.cache=Path(cache)
        self.cache.mkdir(exist_ok=True,parents=True)
        self.root=Path(tempfile.mkdtemp(prefix="session-",dir=self.cache))
        self.log=self.root/"server.log"
        self.proc=None

    def get(self,path):
        with urlopen(f"http://127.0.0.1:{self.port}/"+path,timeout=4) as r:
            return json.load(r)

    def start(self):
        if self.proc and self.proc.poll() is None:
            return self.status()
        with socket.socket() as sock:
            # Keep an open Hermes client pointed at the same endpoint when possible.
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            try:
                sock.bind(("127.0.0.1",getattr(self,"port",0)))
            except OSError:
                print("Old port unavailable. Reopen Hermes after startup.",flush=True)
                sock.bind(("127.0.0.1",0))
            self.port=sock.getsockname()[1]
        env=os.environ.copy()
        env.pop("MINI_STOCK_SITU",None)
        with self.log.open("w") as log:
            self.proc=subprocess.Popen([str(self.binary),"-m",str(self.model),"--host","127.0.0.1",
                "--port",str(self.port),"-c",str(REQUESTED),"-np","1",
                "-b","256","-ub","128","--alias","inkling-2-mini","--no-mmproj","--no-webui",
                "--no-warmup","--jinja","--fit","on","--metrics"],stdout=log,stderr=log,env=env,start_new_session=True)
        try:
            for sec in range(600):
                if self.proc.poll() is not None:
                    raise RuntimeError("Model server exited")
                try:
                    if self.get("health").get("status")=="ok":
                        self.context=validate_context(self.get("props"))
                        self.model_id=self.get("v1/models")["data"][0]["id"]
                        if (self.cache/"ink").is_file():
                            from ink import install_cli
                            try:
                                install_cli(self)
                                return
                            except OSError as error:
                                print("Could not refresh CLI launcher:",error,flush=True)
                        return self.status()
                except (URLError,TimeoutError):
                    pass
                if sec%15==0:
                    print("Loading model",sec,"polls",flush=True)
                time.sleep(1)
            raise TimeoutError("Model load timed out")
        except BaseException:
            self.stop()
            print(self.log.read_text(errors="replace")[-3000:])
            raise

    def status(self):
        if not self.proc or self.proc.poll() is not None:
            raise RuntimeError("Server offline. Start the station again.")
        self.context=validate_context(self.get("props"))
        print("Engine",self.binary.name,"PID",self.proc.pid,"port",self.port,"model",self.model_id,"context",self.context)
        for line in self.log.read_text(errors="replace").splitlines():
            if "offloaded " in line or "MINI_DISPATCH" in line:
                print(line)
        print(snapshot())

    def task(self,question=None,*,repo=None,max_tokens=4096,
             max_iterations=ITERATIONS,time_budget_seconds=SECONDS):
        validate_run(max_iterations,time_budget_seconds)
        import re
        from substrate_limits import check_budget
        if repo is None and question and re.search(r"\bmath[- _]+to[- _]+manim\b",question,re.I):
            repo="HarleyCoops/Math-To-Manim"
        if repo is not None:
            from repo_tools import validate_repo
            validate_repo(repo)
            if not question:
                raise ValueError("Supply a question for the repository")
        self.status()
        check_budget(0,self.context,max_tokens)
        offset=self.log.stat().st_size
        task=Path(tempfile.mkdtemp(prefix="task-",dir=self.root))
        py=self.cache/"hermes/.venv/bin/python"
        args=[] if question is None else ["--ask",question]
        args+=["--max-tokens",str(max_tokens),"--max-iterations",str(max_iterations),
               "--time-budget-seconds",str(time_budget_seconds)]
        if repo:
            args+=["--repo",repo]
        env={k:os.environ[k] for k in ("PATH","LANG","LC_ALL","LD_LIBRARY_PATH") if k in os.environ}
        env.update(HOME=str(task),HERMES_HOME=str(task/"profile"),PYTHONUNBUFFERED="1")
        print("Task folder",task,flush=True)
        start=time.monotonic()
        try:
            run(py,HERE/"hermes_task.py",self.port,self.model_id,task,*args,cwd=task,env=env,timeout=time_budget_seconds)
        except BaseException:
            print(self.log.read_text(errors="replace")[-1600:])
            raise
        print("Task wall time",round(time.monotonic()-start,2),"seconds")
        self.status()
        with self.log.open("rb") as log:
            log.seek(offset)
            recent=log.read().decode(errors="replace")
        for line in recent.splitlines():
            if "eval time" in line and "tokens per second" in line:
                print(line.strip())
        return json.loads((task/"result.json").read_text())

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            print("Stopped model PID",self.proc.pid)
