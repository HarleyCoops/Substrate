"""Reload task code in the existing notebook without restarting Mini."""
def upgrade(active):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    for name in ("station","substrate_limits","repo_tools"):
        sys.modules.pop(name,None)
    from station import Station
    active.status()
    active.__class__=Station
    print("GitHub read tools and dynamic budgets ready. Same server PID",active.proc.pid)
    return active

if __name__=="__main__":
    station=upgrade(station)
