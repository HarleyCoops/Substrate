import socket
import subprocess
import sys
import time
import os
from pi_watch import Reader

target,*opts=sys.argv[1:]
ssh=['ssh','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=3',*opts]
key=subprocess.check_output([*ssh,target,'cat substrate-pi5/live.key'],text=True).strip()
if len(key)!=64 or not all(c in 'abcdef0123456789' for c in key):
    raise RuntimeError('Unexpected key format')
with socket.socket() as s:
    s.bind(('127.0.0.1',0))
    port=s.getsockname()[1]
sample_cmd=('cd substrate-pi5 && while read -r request; do '
            'cat rolling.json || printf null; echo; done')
p=subprocess.Popen([*ssh,'-T','-o','ExitOnForwardFailure=yes','-L',
                    f'127.0.0.1:{port}:127.0.0.1:18095',target,sample_cmd],
                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8')
try:
    for _ in range(80):
        if p.poll() is not None: raise RuntimeError('SSH tunnel closed')
        try:
            with socket.create_connection(('127.0.0.1',port),timeout=0.3): break
        except OSError: time.sleep(.25)
    else: raise TimeoutError('SSH tunnel did not start')
    os.environ.setdefault('HERMES_STREAM_READ_TIMEOUT','900')
    os.environ.setdefault('HERMES_STREAM_STALE_TIMEOUT','900')
    from chat import main
    main(port,key,Reader(p))
finally:
    p.terminate()
    p.wait()
