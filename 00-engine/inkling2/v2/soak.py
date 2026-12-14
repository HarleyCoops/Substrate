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
