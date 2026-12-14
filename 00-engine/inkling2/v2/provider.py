"""Configure only the dedicated Substrate Desktop profile."""
import json
import os
from pathlib import Path
import sys
from urllib.request import urlopen
import hermes_yaml as yaml
from substrate_limits import validate_context

def configure(home, port, model):
    if not 1 <= port <= 65535:
        raise ValueError("Invalid station port")
    url=f"http://127.0.0.1:{port}"
    def get(path):
        with urlopen(url+path,timeout=10) as response:
            return json.load(response)
    context=validate_context(get("/props"))
    if model not in [m["id"] for m in get("/v1/models")["data"]]:
        raise RuntimeError("The active station model was not advertised")
    home.mkdir(mode=0o700,parents=True,exist_ok=True)
    cfg=home/"config.yaml"
    data=(yaml.safe_load(cfg.read_text()) or {}) if cfg.exists() else {}
    data["model"]=dict(default=model,provider="custom",base_url=url+"/v1",
                       api_mode="chat_completions",api_key="local-only",context_length=context)
    data.setdefault("agent",{})["max_turns"]=32
    data["fallback_providers"]=[]
    tmp=home/"config.yaml.new"
    tmp.write_text(yaml.safe_dump(data,sort_keys=False))
    tmp.chmod(0o600)
    tmp.replace(cfg)
    print("Desktop provider",model,url+"/v1",context,flush=True)

if __name__=="__main__":
    configure(Path(os.environ["HERMES_HOME"]),int(sys.argv[1]),sys.argv[2])
