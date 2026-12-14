"""Use the V2 notebook that owns station. Close interactive clients first."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile


def profile_station(active):
    here=Path(__file__).resolve().parent
    folder=active.binary.parent.resolve()
    for item in (folder/"reference",folder/"candidate",active.model,here.parent/"bench.py"):
        if not item.is_file():
            raise FileNotFoundError(item)
    if active.binary.name!="candidate":
        raise RuntimeError("Verify and select the candidate before profiling")
    live=active.proc is not None and active.proc.poll() is None
    if live:
        active.status()
        if active.get("health").get("status")!="ok":
            raise RuntimeError("Station is not ready")
    out=Path(tempfile.mkdtemp(prefix="profile-",dir=active.root))
    print("Saving results to",out,flush=True)
    cmd=[sys.executable,"-u",str(here.parent/"bench.py"),str(active.model),
         "--context","65536","--folder",str(folder),"--dest",str(out),"--kernel"]
    try:
        if live:
            active.stop()
            if active.log.exists():
                active.log.rename(active.root/(out.name+"-prior-server.log"))
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,errors="replace",start_new_session=True) as p:
            try:
                for line in p.stdout:
                    print(line,end="",flush=True)
                if p.wait():
                    raise RuntimeError(f"Benchmark failed. Check {out}/benchmark.json and the server logs")
            except BaseException:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGINT)
                    try:
                        p.wait(30)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid,signal.SIGKILL)
                        p.wait()
                raise
    finally:
        try:
            print("Benchmark archive",shutil.make_archive(str(out),"zip",out))
        finally:
            if live:
                active.start()
                sys.path.insert(0,str(here))
                from ink import install_cli
                install_cli(active)
                print("Station restored. Reopen any Hermes terminal to use the new port.")
    return json.loads((out/"benchmark.json").read_text())


if __name__=="__main__":
    profile_report=profile_station(station)
