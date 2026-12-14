"""Exercise three turns through the same real Hermes terminal process in Linux CI."""
import fcntl
import os
import pty
import re
import select
import signal
import struct
import termios
import time


def check_terminal(cli):
    child, fd = pty.fork()
    if child == 0:
        os.environ.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_COLOR="1")
        fcntl.ioctl(0,termios.TIOCSWINSZ,struct.pack("HHHH",42,140,0,0))
        os.execv(str(cli),[str(cli),"-t","file"])

    def expect(marker, seconds=45):
        end=time.monotonic()+seconds
        raw=b""
        while time.monotonic()<end:
            if select.select([fd],[],[],0.25)[0]:
                try:
                    block=os.read(fd,65536)
                except OSError:
                    break
                if not block:
                    break
                raw=(raw+block)[-120000:]
                if marker in raw:
                    return
        plain=re.sub(rb"\x1b\[[0-9;?]*[A-Za-z]",b"",raw)
        raise AssertionError(f"Missing {marker!r} in terminal: {plain[-1500:]!r}")

    try:
        expect(b"\x1b[?2004h")
        for prompt,answer in [
            ("REPL START remember ALPINE17","READY817"),
            ("REPL READ use read_file on probe.txt","FOUND931"),
            ("REPL RECALL combine both values","COMBINED726"),
        ]:
            time.sleep(1)
            os.write(fd,prompt.encode()+b"\r")
            expect(answer.encode())
            print("Terminal turn verified",answer,flush=True)
        os.write(fd,b"/exit\r")
    finally:
        os.close(fd)
        for _ in range(30):
            if os.waitpid(child,os.WNOHANG)[0]:
                break
            time.sleep(.1)
        else:
            os.kill(child,signal.SIGKILL)
            os.waitpid(child,0)
