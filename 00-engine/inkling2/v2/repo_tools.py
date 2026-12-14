"""Read-only public GitHub snapshots. The caller chooses the repo, never the model."""
import hashlib
import os
from pathlib import PurePosixPath
import re
import subprocess
from urllib.parse import quote

SCHEMA = {"name":"github","description":"Read the selected public repository. list searches file paths by substring. read returns numbered source lines. Start with read README.md.",
          "parameters":{"type":"object","properties":{
              "action":{"type":"string","enum":["list","read"]},
              "path":{"type":"string","description":"Exact file path for read or a substring for list"},
              "start":{"type":"integer","minimum":1,"description":"First line or result, one-based"}},
              "required":["action","path"],"additionalProperties":False}}

def validate_repo(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]{1,100}",name) or name.split("/")[1] in (".",".."):
        raise ValueError("Use a public GitHub owner/repository name")
    return name

def command(*args):
    env=dict(PATH=os.environ["PATH"],GIT_TERMINAL_PROMPT="0",GIT_CONFIG_NOSYSTEM="1",
             GIT_CONFIG_GLOBAL=os.devnull,GIT_LFS_SKIP_SMUDGE="1",HOME=os.devnull)
    p=subprocess.run(args,env=env,capture_output=True,timeout=60)
    if p.returncode:
        raise RuntimeError(f"{args[0]} failed: "+p.stderr.decode(errors="replace")[-400:])
    return p.stdout

class Repository:
    def __init__(self,root,name,tool_limit=64):
        self.tool_limit=tool_limit
        self.name=validate_repo(name)
        self.events=[]
        self.seen=set()
        self.cache={}
        db=str(root/"snapshot.git")
        # Tree metadata only. No working tree, hooks, submodules or repository code.
        command("git","clone","--quiet","--depth=1","--bare","--filter=blob:none",
                "https://github.com/"+self.name+".git",db)
        self.sha=command("git","--git-dir",db,"rev-parse","HEAD").decode().strip()
        if not re.fullmatch("[0-9a-f]{40}",self.sha):
            raise RuntimeError("Unexpected commit ID")
        self.paths={}
        for rec in command("git","--git-dir",db,"ls-tree","-rz","HEAD").split(b"\0"):
            if not rec.startswith((b"100644 ",b"100755 ")):
                continue
            meta,path=rec.split(b"\t",1)
            path=path.decode(errors="replace")
            if any(c in path for c in "\r\n\t") or len(path)>300:
                continue
            self.paths[path]=meta.split()[-1].decode()
        print("Repository",self.name,self.sha,len(self.paths),"regular files",flush=True)

    def lines(self,path):
        if path not in self.paths or path.startswith("/") or ".." in PurePosixPath(path).parts:
            raise ValueError("Unknown file. List matching paths first.")
        if path not in self.cache:
            url=f"https://raw.githubusercontent.com/{self.name}/{self.sha}/{quote(path,safe='/')}"
            raw=command("curl","-q","-fsS","--proto","=https","--max-time","25",
                        "--max-filesize","524288",url)
            if len(raw)>524288 or b"\0" in raw or raw.startswith(b"version https://git-lfs"):
                raise ValueError("Expected a UTF-8 text file under 512 KiB")
            digest=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
            if digest!=self.paths[path]:
                raise ValueError("File content differs from pinned Git object")
            self.cache[path]=raw.decode("utf-8").splitlines()
        return self.cache[path]

    def invoke(self,ident,name,args):
        if not ident or ident in self.seen or name!="github" or len(self.seen)>=self.tool_limit:
            raise ValueError("Invalid, duplicate or excessive GitHub call")
        self.seen.add(ident)
        if not isinstance(args,dict) or set(args)-{"action","path","start"}:
            raise ValueError("Invalid GitHub arguments")
        action,path,start=args.get("action"),args.get("path",""),args.get("start",1)
        if not isinstance(path,str) or len(path)>300 or type(start)!=int or start<1:
            raise ValueError("Invalid path or start")
        event=dict(id=ident,action=action,path=path,start=start,commit=self.sha)
        try:
            if action=="list":
                key=path.strip("/").lower()
                rows=[p for p in self.paths if key in p.lower()]
                limit=50
            elif action=="read":
                rows=self.lines(path)
                limit=120
            else:
                raise ValueError("Only list and read are available")
            excerpt=[]
            used=0
            for i,line in enumerate(rows[start-1:start-1+limit],start):
                entry=f"{i} {line[:800]}"
                if used+len(entry)>9000:
                    break
                excerpt.append(entry)
                used+=len(entry)+1
            if not excerpt or not any(l.strip() for l in rows[start-1:start-1+len(excerpt)]):
                raise ValueError("No results in range")
            end=start+len(excerpt)-1
            event.update(end=end,ok=True)
            result=f"{self.name}@{self.sha} {path} {start}-{end} of {len(rows)}\n"+"\n".join(excerpt)
        except (ValueError,RuntimeError,subprocess.TimeoutExpired) as err:
            result="Tool error: "+str(err)
            event.update(ok=False,error=result)
        self.events.append(event)
        print("GitHub",action,repr(path),f"{start}-{event['end']}" if event["ok"] else result,flush=True)
        return result

    def grounded(self):
        return any(e["action"]=="read" and e["ok"] for e in self.events)
