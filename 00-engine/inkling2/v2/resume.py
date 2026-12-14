"""%run -i this file to upgrade the resident V2 server without a rebuild."""
def restart(old):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    for module in ("station","substrate_limits"):
        sys.modules.pop(module,None)
    from station import Station
    replacement=Station(old.binary,old.model,old.cache)
    if not replacement.binary.is_file() or not replacement.model.is_file():
        raise FileNotFoundError("Missing model or binary. Leaving existing server alone.")
    old.stop()
    replacement.start()
    return replacement

if __name__=="__main__":
    station=restart(station)
    proof=station.task()
