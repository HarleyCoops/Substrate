"""Run an opt-in desktop check in the current Colab VM, without restarting Mini."""
import json
import os
from pathlib import Path
import pwd
import subprocess
import tempfile
from IPython.display import Image, display

def desktop_test(active):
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
    def as_user(*cmd):
        subprocess.run(["runuser","-u",account,"--","env","-i",f"HOME={home}",
                        f"USER={account}","LANG=C.UTF-8","PATH=/usr/local/bin:/usr/bin:/bin",
                        *cmd],check=True,cwd=home)
    # Use a root-owned copy of the launcher, readable from outside the notebook directory.
    scripts=Path(tempfile.mkdtemp(prefix="substrate-ui-"))
    for name in ("desktop.sh","install.sh","desktop_probe.py","hermes_task.py","substrate_limits.py"):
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
    print("Desktop report",folder,flush=True)
    try:
        as_user("xvfb-run","-a","-s","-screen 0 1440x900x24 -nolisten tcp",
                *launcher,str(active.port),active.model_id,folder)
    finally:
        for image in ("before.png","after.png"):
            path=folder/image
            if path.is_file() and not path.is_symlink():
                print(image)
                display(Image(filename=str(path)))
    active.status()
    return json.loads((folder/"result.json").read_text())

if __name__=="__main__":
    desktop_report=desktop_test(station)
