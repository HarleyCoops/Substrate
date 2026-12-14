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
        self.wfile.write(b'{"data":[{"id":"inkling","object":"model"}]}')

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
        print("request",n,[t["function"]["name"] for t in req.get("tools",[])],flush=True)
        assert [t["function"]["name"] for t in req.get("tools",[])]==["workspace"]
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

with tempfile.TemporaryDirectory() as d, ThreadingHTTPServer(("127.0.0.1",0),API) as api:
    threading.Thread(target=api.serve_forever,daemon=True).start()
    subprocess.run([sys.executable,"hermes_task.py",str(api.server_port),"inkling",d],check=True,timeout=120)
    assert json.loads((Path(d)/"result.json").read_text())["passed"]
    api.shutdown()
