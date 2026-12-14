"""Bounded Colab tests. Only log counts and outcomes, never prompt or file contents."""
import json
import os
import signal
import subprocess
import time

def query(cli,prompt,timeout,session=None):
    args=[cli,"--format","stream-json","-t","file","-q",prompt]
    if session:
        args+=["--resume",session]
    with subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,text=True,start_new_session=True) as proc:
        try:
            stdout,stderr=proc.communicate(timeout=timeout)
        except BaseException:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()
            raise
    events=[]
    for line in stdout.splitlines():
        if line.startswith("{"):
            events.append(json.loads(line))
    result=next((e for e in reversed(events) if e.get("type")=="result"),None)
    if proc.returncode or not result or not result.get("session_id") or result.get("exit_code"):
        raise RuntimeError(f"Hermes exit {proc.returncode}, events {[e.get('type') for e in events]}, stderr {stderr[-400:]}")
    result["read_ok"]=any(e.get("type")=="tool_result" and e.get("name")=="read_file"
                          and not e.get("is_error") for e in events)
    return result

def overnight(station,hours=6,interval=600):
    """Probe a resident model. Stop at the deadline or after two consecutive failures."""
    from pathlib import Path
    import tempfile
    import secrets
    from ink import install_cli
    if not 0<hours<=8 or interval<60:
        raise ValueError("Choose up to eight hours and at least 60 seconds between tests")
    cli=install_cli(station)
    server=station.proc
    root=Path(tempfile.mkdtemp(prefix="probe-",dir=station.cache/"workspace"))
    report=station.root/(root.name+".jsonl")
    end=time.monotonic()+hours*3600
    failures=0
    print("Probe log",report,flush=True)
    while time.monotonic()<end:
        start=time.monotonic()
        row=dict(at=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),pid=server.pid,
                 port=station.port,passed=False,stage="health")
        def ask(prompt,session=None):
            left=end-time.monotonic()
            if left<1:
                raise TimeoutError("Deadline reached")
            return query(cli,prompt,min(240,left),session)
        try:
            if server.poll() is not None or station.proc is not server:
                raise RuntimeError("Server exited or changed")
            row["health"]=station.get("health").get("status")
            if row["health"]!="ok":
                raise RuntimeError("Server unhealthy")
            code=secrets.token_hex(5)
            value=secrets.token_hex(6)
            row["stage"]="first"
            first=ask(f"Remember the label {code}. Do not use tools. Reply only READY.")
            if "READY" not in first["text"].upper():
                raise ValueError("Unexpected first answer")
            row["stage"]="followup"
            (root/"probe.txt").write_text(value)
            second=ask(f"Use read_file to read {root.name}/probe.txt. Reply with the earlier label and the file contents only.",first["session_id"])
            row.update(read_ok=second["read_ok"],history_ok=code in second["text"],
                       content_ok=value in second["text"],tokens=second.get("tokens"))
            row["passed"]=row["read_ok"] and row["history_ok"] and row["content_ok"]
        except Exception as exc:
            row["error"]=type(exc).__name__
            row["server_exit"]=server.poll()
        row["elapsed"]=round(time.monotonic()-start,2)
        with report.open("a") as log:
            print(json.dumps(row),file=log)
        print(row,flush=True)
        failures=0 if row["passed"] else failures+1
        if failures>=2 or server.poll() is not None:
            break
        time.sleep(max(0,min(interval,end-time.monotonic())))
    return report

if __name__=="__main__":
    report=overnight(station)
