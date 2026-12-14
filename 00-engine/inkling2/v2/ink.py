"""Create a short terminal launcher for the existing station. No model restart."""
from pathlib import Path
import shlex

def install_cli(active):
    active.status()
    home=active.cache/"cli-profile"
    work=active.cache/"workspace"
    work.mkdir(exist_ok=True)
    binary=active.cache/"hermes/.venv/bin"
    here=Path(__file__).resolve().parent
    launcher=active.cache/"ink"
    command=shlex.join([str(binary/"python"),str(here/"provider.py"),str(active.port),active.model_id])
    chat=shlex.join([str(binary/"hermes"),"chat","--cli","--provider","custom",
                     "--model",active.model_id,"--base-url",f"http://127.0.0.1:{active.port}/v1",
                     "--api-key","local-only"])
    launcher.write_text(f"""#!/bin/bash
set -eu
kill -0 {active.proc.pid} 2>/dev/null || {{ echo 'Station stopped. Rerun the notebook CLI cell.'; exit 1; }}
export HERMES_HOME={shlex.quote(str(home))}
export NO_PROXY=127.0.0.1,localhost
cd {shlex.quote(str(work))}
{command}
exec {chat} "$@"
""")
    launcher.chmod(0o700)
    print("In the Colab terminal run",launcher)
    return launcher

if __name__=="__main__":
    ink=install_cli(station)
