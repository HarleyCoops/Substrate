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
            count=54000 if sum(m["role"]=="tool" for m in req["messages"])>=17 else 250
            self.wfile.write(json.dumps(dict(input_tokens=count)).encode())
            return
        if not self.path.endswith("/chat/completions"):
            return self.send_error(404)
        actions=["read","test","patch","test"]
        n=sum(m["role"]=="tool" for m in req["messages"])
        msg={"role":"assistant","content":"Complete"}
        reason="stop"
        print("request",n,[t["function"]["name"] for t in (req.get("tools") or [])],flush=True)
        github=any(t["function"]["name"]=="github" for t in (req.get("tools") or []))
        desktop=any(t["function"]["name"]=="desktop" for t in (req.get("tools") or []))
        turns=req["messages"]
        history=str(turns)
        selected_path="probe.txt"
        if "Remember the label " in history:
            import re
            actions=[]
            label=re.search(r"Remember the label ([0-9a-f]{8})",history)[1]
            if "Use read_file on " not in history:
                msg["content"]="READY"
            elif not n:
                selected_path=re.search(r"Use read_file on ([^ ]+/code.txt)",history)[1]
                actions=["read_file"]
            else:
                content=" ".join(str(m["content"]) for m in turns if m["role"]=="tool")
                value=re.search(r"\b[0-9a-f]{10}\b",content)[0]
                msg["content"]=label+" "+value if "Without tools, repeat" in history else value
        elif "REPL START" in history:
            actions=[]
            assert req["model"]=="inkling"
            if "REPL READ" in history:
                assert "READY817" in history and "ALPINE17" in history
                assert any(t["function"]["name"]=="read_file" for t in req.get("tools",[]))
                if not n:
                    actions=["read_file"]
                else:
                    assert any(m["role"]=="tool" and "FILE_8127" in str(m) for m in turns)
                    if "REPL RECALL" in history:
                        assert "FOUND931" in history
                        msg["content"]="COMBINED726 ALPINE17 FILE_8127"
                    else:
                        msg["content"]="FOUND931 FILE_8127"
            else:
                msg["content"]="READY817"
        elif "SUBSTRATE RECALL" in str(turns):
            assert req["model"]=="inkling"
            assert any(m["role"]=="user" and "CLI ROUND TRIP" in str(m) for m in turns)
            assert any(m["role"]=="assistant" and "LOCAL_CLI_OK" in str(m) for m in turns)
            assert any(t["function"]["name"]=="read_file" for t in req.get("tools",[]))
            actions=["read_file"]
            if n:
                assert any(m["role"]=="tool" and "FILE_8127" in str(m) for m in turns)
                msg["content"]="LOCAL_CLI_OK FILE_8127"
        elif "CLI ROUND TRIP" in str(req["messages"]):
            assert req["model"]=="inkling"
            actions=[]
            msg["content"]="LOCAL_CLI_OK"
        elif getattr(self.server,"native",False):
            assert req["model"]=="inkling"
            import re
            match=re.search(r"then the number ([0-9]{6})",str(req["messages"]))
            if "FOLLOWUP CHECK" in str(req["messages"]):
                self.server.saw_followup=True
            if "SUBSTRATE CHECK" in str(req["messages"]):
                self.server.saw_chat=True
                print("Received Desktop request for inkling",flush=True)
            actions=[]
            msg["content"]="SUBSTRATE ONLINE "+match[1] if match else "SUBSTRATE ONLINE"
        elif desktop:
            actions=["inspect","settings"]
        elif github:
            assert (req.get("max_tokens") or req.get("max_completion_tokens"))==8192
            actions=["list"]+["read"]*16
            if n==2:
                assert any("Astra-native animation pipeline" in str(m["content"]) for m in req["messages"] if m["role"]=="tool")
        elif req.get("tools"):
            assert [t["function"]["name"] for t in req["tools"]]==["workspace"]
        else:
            assert n==17 or "Reply Complete" in str(req["messages"])
            actions=[]
        if n<len(actions):
            args={"action":actions[n]}
            if actions[n]=="read_file":
                args={"path":selected_path}
            elif github:
                args["path"]="docs/ASTRA_PIPELINE.md"
                args["start"]=max(n,1)
            elif n==2:
                args["expression"]="list(dict.fromkeys(items))"
            tool=dict(id=f"call_{n}",type="function",function=dict(name="read_file" if actions[n]=="read_file" else "github" if github else "desktop" if desktop else "workspace",arguments=json.dumps(args)))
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

if "--native" in sys.argv:
    ctx=65536
    with ThreadingHTTPServer(("127.0.0.1",0),API) as api:
        api.native=True
        api.saw_chat=False
        api.saw_followup=False
        threading.Thread(target=api.serve_forever,daemon=True).start()
        with tempfile.TemporaryDirectory() as d:
            with subprocess.Popen(["bash","desktop.sh",sys.argv[-1],"chat",str(api.server_port),"inkling",d,"live"],
                                  stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as child:
                frames=0
                for line in child.stdout:
                    if not line.startswith("SUBSTRATE_SCREEN "):
                        print(line,end="",flush=True)
                        continue
                    frames+=1
                    if frames==1:
                        assert api.saw_chat
                        child.stdin.write(json.dumps({"message":"FOLLOWUP CHECK. Reply Complete."})+"\n")
                        child.stdin.flush()
                    elif frames==2:
                        child.stdin.close()
                assert child.wait()==0 and frames==2 and api.saw_followup
                print("Verified native chat and follow-up")
        api.shutdown()
elif "--desktop-test" in sys.argv:
    ctx=65536
    with ThreadingHTTPServer(("127.0.0.1",0),API) as api:
        threading.Thread(target=api.serve_forever,daemon=True).start()
        subprocess.run([sys.executable,Path(__file__).with_name("hermes_task.py"),
                        str(api.server_port),"inkling",Path.cwd()/"ui-report",
                        "--desktop","--ask","Inspect the screen and open Settings.",
                        "--max-iterations","4","--max-tokens","1024"],check=True,timeout=90)
        api.shutdown()
elif "--port" in sys.argv:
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
    check_budget(61440,65536)
    check_budget(57344,65536,8192)
    try:
        check_budget(61441,65536)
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
            import upgrade
            app=upgrade.upgrade(app)
            report=app.task("Read Math-To-Manim pipeline documentation",max_tokens=8192)
            assert report["passed"] and report["commit"] and report["actions"][-1]["ok"]
            assert len(report["actions"])==17 and len(report["requests"])==18
            assert report["requests"][-1]["final_reason"]=="context reserve"
            assert report["max_iterations"]==32 and report["time_budget_seconds"]==900
            assert app.proc.pid==pid and app.proc.poll() is None
            from ink import install_cli
            # Hermes can finish background profile writes after the CLI exits.
            # Give it a job-scoped profile outside the transient server tree.
            if os.environ.get("RUNNER_TEMP"):
                profile=tempfile.mkdtemp(prefix="cli-",dir=os.environ["RUNNER_TEMP"])
                (cache/"cli-profile").symlink_to(profile,target_is_directory=True)
            cli=install_cli(app)
            assert os.getsid(pid)==pid
            (cache/"workspace"/"probe.txt").write_text("FILE_8127")
            from soak import query
            first=query(cli,"CLI ROUND TRIP",90)
            assert "LOCAL_CLI_OK" in first["text"]
            second=query(cli,"SUBSTRATE RECALL. Read probe.txt.",90,first["session_id"])
            assert "LOCAL_CLI_OK FILE_8127" in second["text"] and second["read_ok"]
            print("PASS resumed native CLI with real read_file and tool result")
            assert app.proc.pid==pid and app.proc.poll() is None
            print("Verified native Hermes CLI and three tasks on server PID",pid,flush=True)
            from chat import verify_chat
            assert verify_chat(app)
            from terminal_test import check_terminal
            # In this disposable test profile only, disable metrics before first interactive launch.
            subprocess.run([sys.executable,"-c",
                "from hermes_cli.observability.shared_metrics_consent import save_consent; save_consent(False,False)"],
                env=dict(os.environ,HERMES_HOME=str(cache/"cli-profile")),check=True)
            check_terminal(cli)
            assert app.proc.pid==pid and app.proc.poll() is None
            from chat import Chat
            chat=Chat(app)
            assert "LOCAL_CLI_OK" in chat.send("CLI ROUND TRIP")
            prior=app.port
            app.stop()
            assert "FILE_8127" in chat.send("SUBSTRATE RECALL. Read probe.txt.")
            assert chat.last["read_ok"] and app.port==prior and app.proc.pid!=pid
            print("PASS session and file read after provider restart")
        finally:
            app.stop()
        assert app.proc.poll() is not None
