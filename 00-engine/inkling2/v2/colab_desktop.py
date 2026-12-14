"""Run an opt-in desktop check in the current Colab VM, without restarting Mini."""
import json
import os
from pathlib import Path
import pwd
import subprocess
import tempfile
from IPython.display import Image, display

def prepare(active):
    active.status()
    if os.geteuid()!=0 or not Path("/content").is_dir():
        raise RuntimeError("This installer targets the standard Colab Linux runtime")
    here=Path(__file__).resolve().parent
    account="substrateui"
    home=Path("/var/lib/substrateui")
    if not home.exists():
        subprocess.run(["useradd","--system","--create-home","--home-dir",home,
                        "--shell","/usr/sbin/nologin",account],check=True)
    user=pwd.getpwnam(account)
    if user.pw_uid==0 or user.pw_dir!=str(home) or home.is_symlink() or home.stat().st_uid!=user.pw_uid:
        raise RuntimeError("Unexpected desktop account")
    def command(*cmd):
        return ["runuser","-u",account,"--","env","-i",f"HOME={home}",
                        f"USER={account}","LANG=C.UTF-8","PATH=/usr/local/bin:/usr/bin:/bin",
                        *cmd]
    def as_user(*cmd):
        subprocess.run(command(*cmd),check=True,cwd=home)
    # Use a root-owned copy of the launcher, readable from outside the notebook directory.
    scripts=Path(tempfile.mkdtemp(prefix="substrate-ui-"))
    for name in ("desktop.sh","install.sh","desktop_probe.py","hermes_task.py","substrate_limits.py",
                 "provider.py","desktop_chat.cjs"):
        (scripts/name).write_bytes((here/name).read_bytes())
        (scripts/name).chmod(0o644)
    scripts.chmod(0o755)
    launcher=["bash",scripts/"desktop.sh",home]
    if not (home/"ready-v1").is_file():
        env=dict(os.environ,DEBIAN_FRONTEND="noninteractive")
        subprocess.run(["apt-get","update","-qq"],check=True,env=env)
        subprocess.run(["apt-get","install","-y","-qq","xvfb","xauth","openbox","xdotool",
                        "scrot","tesseract-ocr","libgtk-3-0","libnss3",
                        "libasound2t64" if "24.04" in Path("/etc/os-release").read_text() else "libasound2",
                        "libgbm1","libxss1","xz-utils"],check=True,env=env)
        as_user(*launcher,"build")
        as_user("touch",home/"ready-v1")
    folder=Path(tempfile.mkdtemp(prefix="probe-",dir=home))
    os.chown(folder,user.pw_uid,user.pw_gid)
    return home,folder,command("xvfb-run","-a","-s","-screen 0 1440x900x24 -nolisten tcp",*launcher)

def desktop_test(active):
    home,folder,launch=prepare(active)
    print("Desktop report",folder,flush=True)
    try:
        subprocess.run([*launch,str(active.port),active.model_id,folder],check=True,cwd=home)
    finally:
        for image in ("before.png","after.png"):
            path=folder/image
            if path.is_file() and not path.is_symlink():
                print(image)
                display(Image(filename=str(path)))
    active.status()
    return json.loads((folder/"result.json").read_text())

class DesktopChat:
    """Use one native Hermes window for a series of notebook messages."""
    def __init__(self,active):
        import queue
        import threading
        home,folder,launch=prepare(active)
        self.active=active
        self.server=active.proc
        self.out=queue.Queue()
        start=active.log.stat().st_size
        self.proc=subprocess.Popen([*launch,"chat",str(active.port),active.model_id,folder,"live"],
            cwd=home,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            text=True,errors="replace",start_new_session=True)
        def reader():
            for line in self.proc.stdout:
                self.out.put(line)
            self.out.put(None)
        threading.Thread(target=reader,daemon=True).start()
        try:
            self._receive(510)
            with active.log.open("rb") as log:
                log.seek(start)
                timings=[line for line in log.read().decode(errors="replace").splitlines()
                         if "eval time" in line and "tokens per second" in line]
            if not timings:
                raise RuntimeError("Desktop replied but no new station timings confirmed local inference")
            print("Station PID",self.server.pid,timings[-1])
        except BaseException:
            self.close()
            raise

    def _receive(self,timeout):
        import base64
        import time
        import queue
        end=time.monotonic()+timeout
        while True:
            try:
                line=self.out.get(timeout=max(0,end-time.monotonic()))
            except queue.Empty:
                raise TimeoutError("No Desktop response before timeout") from None
            if line is None:
                raise RuntimeError("Desktop exited. See the launcher output above.")
            if line.startswith("SUBSTRATE_SCREEN "):
                display(Image(data=base64.b64decode(line.split()[1]),format="png"))
                return
            print(line,end="",flush=True)

    def _command(self,data):
        if self.server.poll() is not None or self.active.proc is not self.server:
            raise RuntimeError("Station changed. Close Desktop and reconnect.")
        self.proc.stdin.write(json.dumps(data)+"\\n")
        self.proc.stdin.flush()
        self._receive(30)

    def send(self,message):
        """Submit text, then show the window. Generation continues asynchronously."""
        if not isinstance(message,str) or not message.strip():
            raise ValueError("A message is required")
        self._command({"message":message})

    def screen(self):
        self._command({})

    def close(self):
        import signal
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=12)
            except (BrokenPipeError,subprocess.TimeoutExpired):
                if self.proc.poll() is None:
                    os.killpg(self.proc.pid,signal.SIGTERM)
                    self.proc.wait(timeout=10)

if __name__=="__main__":
    desktop_report=desktop_test(station)
