"""Exercise real Hermes with a deterministic loopback OpenAI test double."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import sys

class API(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.end_headers()
        if self.path=="/health":
            self.wfile.write(b'{"status":"ok"}')
            return
        if self.path in ("/props","/v1/props"):
            meta={"default_generation_settings":{"n_ctx":ctx}}
        else:
            meta={"data":[{"id":"inkling","object":"model","meta":{"n_ctx":ctx}}]}
        self.wfile.write(json.dumps(meta).encode())

    def do_POST(self):
        req=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/input_tokens"):
            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.end_headers()
            self.wfile.write(b'{"input_tokens":250}')
            return
        if not self.path.endswith("/chat/completions"):
            return self.send_error(404)
        actions=["read","test","patch","test"]
        n=sum(m["role"]=="tool" for m in req["messages"])
        msg={"role":"assistant","content":"Complete"}
        reason="stop"
        print("request",n,[t["function"]["name"] for t in (req.get("tools") or [])],flush=True)
        if req.get("tools"):
            assert [t["function"]["name"] for t in req["tools"]]==["workspace"]
        else:
            assert "Reply Complete" in str(req["messages"])
            actions=[]
        if n<len(actions):
            args={"action":actions[n]}
            if n==2:
                args["expression"]="list(dict.fromkeys(items))"
            tool=dict(id=f"call_{n}",type="function",function=dict(name="workspace",arguments=json.dumps(args)))
            if req.get("stream"):
                tool["index"]=0
            msg.update(content=None,tool_calls=[tool])
            reason="tool_calls"
        body=dict(id="chatcmpl-local",object="chat.completion",created=1,model="inkling",
                  choices=[dict(index=0,finish_reason=reason,message=msg)],usage=dict(prompt_tokens=100,completion_tokens=10,total_tokens=110))
        stream=req.get("stream")
        if stream:
            body.update(object="chat.completion.chunk",choices=[dict(index=0,finish_reason=None,delta=msg)])
            wire="data: "+json.dumps(body)+"\n\n"
            body["choices"]=[dict(index=0,finish_reason=reason,delta={})]
            wire+="data: "+json.dumps(body)+"\n\ndata: [DONE]\n\n"
        else:
            wire=json.dumps(body)
        self.send_response(200)
        self.send_header("Content-Type","text/event-stream" if stream else "application/json")
        self.end_headers()
        self.wfile.write(wire.encode())

if "--port" in sys.argv:
    ctx=int(sys.argv[sys.argv.index("-c")+1])
    assert ctx==65536 and sys.argv[sys.argv.index("-np")+1]=="1"
    with ThreadingHTTPServer(("127.0.0.1",int(sys.argv[sys.argv.index("--port")+1])),API) as api:
        api.serve_forever()
else:
    import station
    from substrate_limits import check_budget,validate_context
    for size in [None,4096,63999]:
        try:
            validate_context({"default_generation_settings":{"n_ctx":size}})
        except RuntimeError:
            pass
        else:
            raise AssertionError(size)
    check_budget(64512,65536)
    try:
        check_budget(64513,65536)
    except ValueError:
        pass
    else:
        raise AssertionError("oversized prompt")
    print("4096-token regression and output reserve passed")
    import os
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        gpu=root/"nvidia-smi"
        gpu.write_text("#!/bin/sh\necho 'Simulated CPU endpoint'\n")
        gpu.chmod(0o700)
        os.environ["PATH"]=str(root)+os.pathsep+os.environ["PATH"]
        cache=root/"cache"
        cache.mkdir()
        (cache/"hermes").symlink_to(Path(sys.executable).parents[2],target_is_directory=True)
        server=root/"candidate"
        server.write_text("#!/bin/sh\n"+f'exec "{sys.executable}" "{Path(__file__).resolve()}" "$@"\n')
        server.chmod(0o700)
        (root/"test.gguf").touch()
        binary,weights=station.reuse("candidate",root/"test.gguf",root)
        app=station.Station(binary,weights,cache)
        try:
            app.start()
            import resume
            old=app
            app=resume.restart(old)
            assert old.proc.poll() is not None
            assert app.context==65536
            pid=app.proc.pid
            assert app.task()["passed"]
            assert app.task("Reply Complete")["answer"]=="Complete"
            assert app.proc.pid==pid and app.proc.poll() is None
            print("Verified two tasks on server PID",pid)
        finally:
            app.stop()
        assert app.proc.poll() is not None
