import socket
import subprocess
import sys
import time
import os
from pathlib import Path

target,*opts=sys.argv[1:]
ssh=['ssh','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=3',*opts]
key=subprocess.check_output([*ssh,target,'cat substrate-pi5/live.key'],text=True).strip()
if len(key)!=64 or not all(c in 'abcdef0123456789' for c in key):
    raise RuntimeError('Unexpected key format')
with socket.socket() as s:
    s.bind(('127.0.0.1',0))
    port=s.getsockname()[1]
p=subprocess.Popen([*ssh,'-N','-o','ExitOnForwardFailure=yes','-L',
                    f'127.0.0.1:{port}:127.0.0.1:18095',target])
try:
    for _ in range(80):
        if p.poll() is not None: raise RuntimeError('SSH tunnel closed')
        try:
            with socket.create_connection(('127.0.0.1',port),timeout=0.3): break
        except OSError: time.sleep(.25)
    else: raise TimeoutError('SSH tunnel did not start')
    subprocess.run([sys.executable,str(Path(__file__).with_name('chat.py'))],
          env=dict(os.environ,PI_CHAT_KEY=key,PI_CHAT_PORT=str(port)),check=True)
finally:
    p.terminate()
    p.wait()
