"""Sequential ABCCBA comparison. Keep the raw observations and fail closed."""
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from run import compare, probe

def output(*cmd):
    return subprocess.check_output(cmd,text=True).strip()

def main(model):
    report = dict(gpu=output("nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv"),
                  port=output("git","rev-parse","HEAD"), model=str(model), runs=[])
    baseline = None
    placement = None
    path = Path("benchmark.json")
    prompts = ["List the first 100 prime numbers in ascending order."] * 3
    for arm in ["reference","host","ptx","ptx","host","reference"]:
        engine = "reference" if arm=="reference" else "candidate"
        if arm=="host":
            os.environ["MINI_STOCK_SITU"]="1"
        else:
            os.environ.pop("MINI_STOCK_SITU",None)
        rows = probe(engine,model,prompts,128,benchmark=True)
        log = Path(engine+".log").read_text(errors="replace")
        hit = "MINI_DISPATCH situ 1152x8" in log
        offload = re.findall(r"offloaded (\d+/\d+) layers to GPU",log)
        rates = [r["timings"]["predicted_per_second"] for r in rows]
        report["runs"].append(dict(arm=arm,dispatch=hit,offload=offload,rates=rates,traces=rows))
        path.write_text(json.dumps(report,indent=2))
        if hit != (arm=="ptx"):
            raise RuntimeError("GPU kernel dispatch did not match arm "+arm)
        if not offload or int(offload[-1].split("/")[0])==0:
            raise RuntimeError("Cannot establish GPU offload. See "+engine+".log")
        if placement is None:
            placement = offload
        if placement != offload:
            raise RuntimeError("Offload differs between runs")
        if baseline is None:
            baseline = rows[0]
        for row in rows:
            compare([baseline],[row])
    rates = {arm:median(x for r in report["runs"] if r["arm"]==arm for x in r["rates"])
             for arm in ("reference","host","ptx")}
    report.update(median_decode_tps=rates,ptx_vs_host=rates["ptx"]/rates["host"],
                  ptx_vs_reference=rates["ptx"]/rates["reference"])
    path.write_text(json.dumps(report,indent=2))
    print("Median decode tokens/s",rates)
    print("PTX / host-only",report["ptx_vs_host"],"PTX / stock",report["ptx_vs_reference"])

if __name__=="__main__":
    main(sys.argv[1])
