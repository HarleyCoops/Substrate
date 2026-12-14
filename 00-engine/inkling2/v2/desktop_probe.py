"""Small fixed UI vocabulary on the temporary Linux display."""
from pathlib import Path
import os
import subprocess
import time

SCHEMA={"name":"desktop","description":"Inspect the Hermes window or open Settings once.",
        "parameters":{"type":"object","properties":{"action":{"type":"string",
        "enum":["inspect","settings"]}},"required":["action"],"additionalProperties":False}}

class Desktop:
    def __init__(self,root):
        if not os.environ.get("DISPLAY") or os.geteuid()==0:
            raise RuntimeError("Run via the private desktop launcher as a regular user")
        self.root=Path(root)
        self.events=[]

    def invoke(self,ident,name,args):
        step=len(self.events)
        if (not ident or any(e["id"]==ident for e in self.events) or name!="desktop"
            or step>=2 or args!={"action":("inspect","settings")[step]}):
            raise ValueError("Expected inspect followed by settings")
        title=subprocess.check_output(["xdotool","getactivewindow","getwindowname"],text=True)
        if "hermes" not in title.lower():
            raise RuntimeError("Expected a focused Hermes window")
        if step:
            subprocess.run(["xdotool","key","ctrl+comma"],check=True)
            time.sleep(3)
        image=self.root/("after.png" if step else "before.png")
        subprocess.run(["scrot","-o",str(image)],check=True)
        result=subprocess.check_output(["tesseract",str(image),"stdout"],text=True)[:2500]
        self.events.append(dict(id=ident,action=args["action"],result=result))
        print("Desktop",args["action"],result[:600],flush=True)
        return result

    def verified(self):
        if len(self.events)!=2:
            return False
        before,after=[e["result"].lower() for e in self.events]
        markers=("search settings","how hermes works for you","choose the main model")
        return bool(before.strip()) and "settings" in after and any(
            marker in after and marker not in before for marker in markers)

if __name__=="__main__":
    probe=Desktop(Path.cwd())
    for action in ("inspect","settings"):
        probe.invoke(action,"desktop",{"action":action})
    if not probe.verified():
        raise RuntimeError("Settings transition unverified")
