"""Run with %run -i in the notebook that owns station."""
def connect(active,previous=None):
    import sys
    from pathlib import Path
    if previous is not None:
        previous.close()
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    sys.modules.pop("colab_desktop",None)
    from colab_desktop import DesktopChat
    return DesktopChat(active)

if __name__=="__main__":
    desktop=connect(station,globals().get("desktop"))
