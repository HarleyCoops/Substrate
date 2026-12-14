"""Stock / host / host + PTX comparison with retained diagnostics."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile
import time

from run import compare, probe

HERE = Path(__file__).resolve().parent
ARMS = ("reference", "host", "ptx")
ORDER = ARMS + ARMS[::-1]
MARKER = "MINI_DISPATCH situ 1152x8"
PROMPT = "List the first 100 prime numbers in ascending order."


def output(*command):
    return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()


def revision(folder):
    try:
        return output("git", "-C", folder, "rev-parse", "HEAD")
    except (OSError, subprocess.CalledProcessError):
        return None


def check_log(text, arm, expected):
    counts = re.findall(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers to GPU", text)
    if not counts or int(counts[-1][0]) == 0:
        raise RuntimeError("No positive GPU offload count in level 4 log")
    placement = "/".join(counts[-1])
    if expected and expected != placement:
        raise RuntimeError(f"GPU placement changed from {expected} to {placement}")
    if (MARKER in text) != (arm == "ptx"):
        raise RuntimeError(f"Unexpected SiTU dispatch for {arm}")
    return placement


def summarize(runs):
    if [r["arm"] for r in runs] != list(ORDER):
        raise ValueError("Incomplete comparison")
    stats = {}
    for arm in ARMS:
        rows = [row for run in runs if run["arm"] == arm for row in run["traces"]]
        values = {
            "decode_tps": [r["timings"]["predicted_per_second"] for r in rows],
            "prompt_ms": [r["timings"]["prompt_ms"] for r in rows],
            "tokenize_rpc_ms": [r["tokenize_ms"] for r in rows],
            "completion_rpc_ms": [r["completion_ms"] for r in rows],
        }
        if any(not math.isfinite(x) or x <= 0 for x in values["decode_tps"]):
            raise ValueError("Invalid decode rate")
        stats[arm] = {k:dict(median=median(v), minimum=min(v), maximum=max(v)) for k,v in values.items()}
    rates = {a:s["decode_tps"]["median"] for a,s in stats.items()}
    return dict(metrics=stats, median_decode_tps=rates,
                host_vs_reference=rates["host"]/rates["reference"],
                ptx_vs_host=rates["ptx"]/rates["host"],
                ptx_vs_reference=rates["ptx"]/rates["reference"])


@contextmanager
def telemetry(folder):
    with (folder/"gpu.csv").open("w") as log:
        p = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,"
            "memory.used,power.draw,temperature.gpu,clocks.sm", "--format=csv", "-lms", "500"],
            stdout=log, stderr=log)
        try:
            yield
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait()
            else:
                print("GPU sampling ended early. See gpu.csv")


def kernel_profile(folder, dest):
    work = Path((folder/"build-path").read_text().strip())
    headers = work/"ggml/src/ggml-cuda"
    for name in ("stock_situ.cuh", "mini_situ.cuh"):
        if not (headers/name).is_file():
            raise FileNotFoundError(headers/name)
    arch = output("nvidia-smi","--query-gpu=compute_cap","--format=csv,noheader").splitlines()[0].replace(".","")
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/"situ"
        output("nvcc","-std=c++17","-O3","-arch=sm_"+arch,"-I"+str(headers), HERE/"check_gpu.cu","-o",exe)
        raw = output(exe,"--profile")
    (dest/"kernel.txt").write_text(raw)
    results = {}
    for layout in ("separate","interleaved"):
        med = {}
        for variant in ("stock","ptx"):
            times = [float(line.split()[-1]) for line in raw.splitlines()
                     if line.startswith(f"SITU {layout} {variant} ")]
            if len(times)!=10 or min(times)<=0:
                raise RuntimeError("Incomplete kernel samples")
            med[variant] = median(times)
        results[layout] = dict(median_us=med, speedup=med["stock"]/med["ptx"])
    return results


def main(model, folder=HERE, context=4096, dest=None, kernel=False):
    folder = Path(folder).resolve()
    dest = Path(dest or tempfile.mkdtemp(prefix="profile-", dir=folder)).resolve()
    dest.mkdir(parents=True,exist_ok=True)
    path = dest/"benchmark.json"
    if path.exists():
        raise FileExistsError(f"Choose a new report directory, {path} exists")
    print("Profile directory", dest, flush=True)
    report = dict(status="running",context=context,runs=[],model=Path(model).name,
                  harness_revision=revision(HERE),folder_revision=revision(folder))
    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report,indent=2))
        tmp.replace(path)
    save()
    placement = baseline = None
    try:
        report["gpu"]=output("nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv")
        report["sha256"]={arm:hashlib.sha256((folder/arm).read_bytes()).hexdigest()
                          for arm in ("reference","candidate")}
        for i,arm in enumerate(ORDER,1):
            engine = "reference" if arm=="reference" else "candidate"
            env = os.environ.copy()
            env.pop("MINI_STOCK_SITU",None)
            if arm=="host":
                env["MINI_STOCK_SITU"]="1"
            artifacts = dest/f"{i}-{arm}"
            artifacts.mkdir()
            entry = dict(arm=arm,folder=artifacts.name,started=time.time())
            report["runs"].append(entry)
            save()
            print(f"[{i}/6] {arm}", flush=True)
            with telemetry(artifacts):
                rows=probe(engine,model,[PROMPT]*3,128,benchmark=True,context=context,
                           folder=folder,artifacts=artifacts,env=env)
            log = (artifacts/(engine+".log")).read_text(errors="replace")
            entry.update(traces=rows,dispatch=MARKER in log,finished=time.time())
            placement=check_log(log,arm,placement)
            entry["offload"]=placement
            baseline=baseline or rows[0]
            for row in rows:
                compare([baseline],[row])
                if row["timings"].get("prompt_n") != baseline["timings"].get("prompt_n"):
                    raise RuntimeError("Different evaluated prompt lengths")
            entry["rates"]=[row["timings"]["predicted_per_second"] for row in rows]
            save()
        report.update(summarize(report["runs"]),status="complete")
        save()
        print("Median decode tokens/s",report["median_decode_tps"])
        for key in ("host_vs_reference","ptx_vs_host","ptx_vs_reference"):
            print(key, f"{report[key]:.4f}x ({100*(report[key]-1):+.2f}%)")
    except BaseException as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        save()
        print("Comparison stopped.", report["error"], "See", path, flush=True)
        raise
    if kernel:
        try:
            report["kernel"]=kernel_profile(folder,dest)
            print("Isolated SiTU",report["kernel"])
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
            report["kernel_error"]=getattr(exc,"output",None) or str(exc)
            print("Separate kernel profile unavailable:",report["kernel_error"])
        save()
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--folder",type=Path,default=HERE)
    parser.add_argument("--context",type=int,default=4096)
    parser.add_argument("--dest",type=Path)
    parser.add_argument("--kernel",action="store_true")
    args=parser.parse_args()
    main(args.model,args.folder,args.context,args.dest,args.kernel)
