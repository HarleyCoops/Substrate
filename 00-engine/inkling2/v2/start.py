"""Run with IPython %run -i after V1 verification in the same runtime."""
def launch(v1_engine,v1_model,previous):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from station import Station, CACHE, HERE, run, reuse
    if previous is not None and previous.proc and previous.proc.poll() is None:
        previous.status()
        return previous
    binary,weights=reuse(v1_engine,v1_model,Path.cwd())
    run("bash",HERE/"install.sh",CACHE)
    instance=Station(binary,weights)
    instance.start()
    return instance

if __name__=="__main__":
    if "engine" not in globals() or "model" not in globals():
        raise RuntimeError("This shortcut needs V1 variables. Use Agent.ipynb for a fresh runtime.")
    station=launch(engine,model,globals().get("station"))
    proof=station.task()
