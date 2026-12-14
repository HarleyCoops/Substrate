"""Test the isolated Linux UI without giving a model a general shell."""
import os
import subprocess
import time

def screen():
    subprocess.run(["scrot","-o","/tmp/probe.png"],check=True)
    return subprocess.check_output(["tesseract","/tmp/probe.png","stdout"],text=True)

def settings():
    title=subprocess.check_output(["xdotool","getactivewindow","getwindowname"],text=True)
    if "hermes" not in title.lower():
        raise RuntimeError("Expected a focused Hermes window")
    subprocess.run(["xdotool","key","ctrl+comma"],check=True)
    time.sleep(3)

if __name__=="__main__":
    assert os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("DISPLAY")==":88"
    before=screen()
    print("Before",before[:600],flush=True)
    settings()
    after=screen()
    print("After",after[:600],flush=True)
    assert "settings" in after.lower() and before!=after
