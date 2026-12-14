"""Prepare a fresh failing exercise. Keep the verifier out of the editable files."""
from pathlib import Path
import subprocess
import sys
import tempfile

SOURCE="""def max_drawdown(nav):
    return 1 - min(nav) / max(nav)
"""
CHECK="""from risk import max_drawdown
from math import isclose
cases = [([100,120,90,110,80,130],1/3), ([100,105,110],0), ([120,60,90],0.5)]
for nav, expected in cases:
    got = max_drawdown(nav)
    print(nav, "expected", expected, "got", got)
    assert isclose(got, expected, abs_tol=1e-10)
print("PASS 3/3")
"""

def prepare_demo(active):
    active.status()
    workspace=active.cache/"workspace"
    workspace.mkdir(exist_ok=True)
    root=Path(tempfile.mkdtemp(prefix="risk-",dir=workspace))
    (root/"risk.py").write_text(SOURCE)
    (root/"check.py").write_text(CHECK)
    baseline=subprocess.run([sys.executable,"-B","check.py"],cwd=root,capture_output=True,text=True)
    print("Before repair",baseline.stdout.strip())
    if not baseline.returncode or "AssertionError" not in baseline.stderr:
        raise RuntimeError("Expected the fixture to fail")
    print("Monitor in a second terminal:", "tail -n 0 -F",active.log)
    print("Paste into the Hermes terminal:")
    print(f"In {root.name}, read risk.py and check.py. Run check.py to reproduce the failure. "
          "Fix only risk.py to compute maximum percentage drawdown as a positive fraction in one pass. "
          "Rerun check.py and explain the failing case. Show tool results.")
    return root

def verify_demo(root):
    if (root/"check.py").read_text()!=CHECK:
        raise RuntimeError("Test file changed")
    print((root/"risk.py").read_text())
    subprocess.run([sys.executable,"-B","-c",CHECK+"""
assert isclose(max_drawdown([100,90,200,150,250]),0.25)
assert isclose(max_drawdown([75,75,75]),0)
print("PASS 2/2 additional cases")
"""],cwd=root,check=True,timeout=10)

if __name__=="__main__":
    risk_demo=prepare_demo(station)
