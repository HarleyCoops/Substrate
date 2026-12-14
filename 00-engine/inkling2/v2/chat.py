"""Stateful notebook interface to the native Hermes CLI, backed by the resident model."""
from pathlib import Path
import sys
import threading


class Chat:
    def __init__(self, active, session=None):
        self.station=active
        self.session=session
        self.last=None
        self.workspace=active.cache/"workspace"
        self._lock=threading.Lock()
        self._server=None
        self._connect()

    def _connect(self):
        from ink import install_cli
        active=self.station
        if active.proc is None or active.proc.poll() is not None:
            if active.log.exists():
                import time
                active.log.rename(active.root/f"server-{time.time_ns()}.log")
            print("Starting Mini from the existing binary and weights.",flush=True)
            active.start()
        if active.get("health").get("status")!="ok":
            raise RuntimeError("Mini is not ready. Check station.log before continuing.")
        if self._server is not active.proc:
            self.cli=install_cli(active)
            self._server=active.proc

    def send(self,message,timeout=900):
        from soak import query
        if not isinstance(message,str) or not message.strip():
            raise ValueError("Enter a message")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Wait for the current reply")
        try:
            self.last=None
            self._connect()
            def show(event):
                status="running" if event["type"]=="tool_use" else ("failed" if event.get("is_error") else "done")
                print(event["name"],status,flush=True)
            try:
                result=query(self.cli,message,timeout,self.session,on_tool=show)
            except Exception as exc:
                raise RuntimeError(f"Turn failed on port {self.station.port}. Server exit={self._server.poll()}. "
                                   f"No automatic retry. Check {self.station.log}. {exc}") from exc
            self.last=result
            self.session=result["session_id"]
            if not result["text"].strip():
                raise RuntimeError("Hermes returned an empty reply. Check chat.last before retrying.")
            return result["text"]
        finally:
            self._lock.release()

    def new(self):
        return Chat(self.station)


def verify_chat(active):
    """Check a fresh session without changing the user's conversation."""
    import secrets
    import tempfile
    test=Chat(active)
    label=secrets.token_hex(4)
    code=secrets.token_hex(5)
    first=test.send(f"Remember the label {label}. Do not use tools. Reply only READY.")
    print("1",first)
    if "READY" not in first.upper():
        raise RuntimeError("First reply did not acknowledge the label")
    with tempfile.TemporaryDirectory(dir=test.workspace) as d:
        path=Path(d)/"code.txt"
        path.write_text(code)
        second=test.send(f"Use read_file on {path.relative_to(test.workspace)} and return only the code inside.")
        print("2",second)
        if not test.last["read_ok"] or code not in second:
            raise RuntimeError("Missing file read or wrong code")
    third=test.send("Without tools, repeat the original label and the code you just read.")
    print("3",third)
    if test.last["tools"] or label not in third or code not in third:
        raise RuntimeError("Follow-up did not recall both values without tools")
    print("PASS three turns, file read and recall")
    return test.session


def connect(active):
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    for module in ("ink","soak","station","substrate_limits"):
        sys.modules.pop(module,None)
    from station import Station
    active.__class__=Station
    return Chat(active)


if __name__=="__main__":
    chat=connect(station)
    print("Ready. Use print(chat.send('Hello')) to start.")
