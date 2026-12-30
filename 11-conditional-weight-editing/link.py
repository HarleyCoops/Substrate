"""Private current-process companion for the link-time ARM64 interposer."""
import fcntl
import os
from pathlib import Path
import select
import socket
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'08-intellect4-pi5'
BIN = HERE/'build/i4-gated'
sys.path.insert(0,str(BASE/'edit'))
from pi5_verify_edits import Pi5PipeEngine, load_tokenizer  # noqa: E402


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


class Gated(Pi5PipeEngine):
    def __init__(self, store, routes, width, cache=2048):
        check(0 < width <= 2048, 'invalid activation width')
        self.width = width
        self.args = [str(BIN),'--store',str(store),'--cache-mib',str(cache),
                     '--prefill-batch','64','--max-seq','256','--io-mode','pread',
                     '--ignore-eos','--pipe','--kv-f32','--routes',str(routes)]
        self.sock, peer = socket.socketpair()
        self.sock.settimeout(360)
        with peer:
            fd = fcntl.fcntl(peer, fcntl.F_DUPFD_CLOEXEC, 198)
            try:
                check(fd == 198,'private fd unavailable')
                self.proc = subprocess.Popen(self.args,pass_fds=(fd,),stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
                    env={k:v for k,v in os.environ.items() if k!='SUBSTRATE_ROUTES'})
            finally:
                os.close(fd)
        try:
            self.initial_stats = self.stats()
        except BaseException:
            self.close()
            raise

    def send(self, line):
        check('\n' not in line and '\r' not in line, 'invalid command')
        if self.proc.stdin is None:
            raise RuntimeError('missing engine stdin')
        self.proc.stdin.write(line+'\n')
        self.proc.stdin.flush()

    def reply(self):
        if self.proc.stdout is None:
            raise RuntimeError('missing engine stdout')
        if not select.select([self.proc.stdout],[],[],360)[0]:
            raise TimeoutError('engine stalled')
        answer = self.proc.stdout.readline()
        check(bool(answer), f'engine EOF {self.proc.poll()}')
        return answer.strip()

    def cmd(self, line):
        self.send(line)
        return self.reply()

    def key(self):
        data = bytearray()
        while len(data) < self.width*4:
            ready = select.select([self.sock,self.proc.stdout],[],[],360)[0]
            if self.sock not in ready:
                raise RuntimeError('no activation before engine reply/timeout')
            chunk = self.sock.recv(self.width*4-len(data))
            check(bool(chunk),'short activation')
            data.extend(chunk)
        key = np.frombuffer(data,dtype='<f4').copy()
        check(np.isfinite(key).all() and np.any(key), 'invalid activation')
        return key

    def generate(self, token, size, decide):
        check(1 <= size <= 6 and token >= 0, 'generation bounds')
        self.send(f'GEN {size} {token}')
        keys = []
        for _ in range(size):
            key = self.key()
            keys.append(key)
            active = decide(key)
            check(type(active) is bool, 'gate must return bool')
            self.sock.sendall(bytes([active]))
        reply = self.reply()
        check(reply.startswith('OK '),reply)
        ids = list(map(int,reply[3:].split(',')))
        check(len(ids)==size,'incomplete generation')
        return ids,keys

    def close(self):
        self.sock.close()
        try:
            if self.proc.poll() is None:
                self.send('QUIT')
                self.proc.wait(timeout=5)
        except (BrokenPipeError,subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()
        finally:
            for f in (self.proc.stdin,self.proc.stdout,self.proc.stderr):
                if f: f.close()
