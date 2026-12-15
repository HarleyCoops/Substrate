from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
import threading,json
from unittest.mock import patch
from chat import connect,turn
calls=[]
interpretation='The latest visible push to test was December 14 at 12:12:12 UTC.'
class Mock(BaseHTTPRequestHandler):
    def send(self,o):
        data=json.dumps(o).encode()
        self.send_response(200)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        self.send(dict(default_generation_settings=dict(n_ctx=65536),data=[dict(id='inkling-2-mini')]))
    def do_POST(self):
        r=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path=='/api/show': return self.send(dict(model_info={'llama.context_length':65536}))
        if self.path.endswith('tokenize'): return self.send(dict(tokens=[1]))
        assert self.headers.get('Authorization')=='Bearer test-only'
        calls.append(r)
        msg=dict(role='assistant',content='42')
        reason='stop'
        if len(calls)==1:
            msg=dict(role='assistant',content=None,tool_calls=[dict(id='m1',type='function',function=dict(name='multiply',arguments='{"a":6,"b":7}'))])
            reason='tool_calls'
        if len(calls)==4:
            msg=dict(role='assistant',content=None,tool_calls=[dict(id='g1',type='function',function=dict(name='github_push',arguments='{"repo":"HarleyCoops/Math-To-Manim"}'))])
            reason='tool_calls'
        if len(calls)==5:
            msg['content']=interpretation
        if r.get('stream'):
            self.send_response(200)
            self.send_header('Content-Type','text/event-stream')
            self.end_headers()
            for call in msg.get('tool_calls',[]): call['index']=0
            for delta,finish in [(msg,None),({},reason)]:
                data=dict(id='chatcmpl-1',object='chat.completion.chunk',created=1,model='inkling-2-mini',
                          choices=[dict(index=0,delta=delta,finish_reason=finish)])
                self.wfile.write(('data: '+json.dumps(data)+'\n\n').encode())
            self.wfile.write(b'data: [DONE]\n\n')
            return
        self.send(dict(id='chatcmpl-1',object='chat.completion',created=1,model='inkling-2-mini',
            choices=[dict(index=0,message=msg,finish_reason=reason)],usage=dict(prompt_tokens=15,completion_tokens=2,total_tokens=17)))
s=ThreadingHTTPServer(('127.0.0.1',0),Mock)
threading.Thread(target=s.serve_forever,daemon=True).start()
agent=connect(s.server_port,'test-only')
history=[]
turn(agent,'Multiply 6 by 7',history)
turn(agent,'Repeat it',history)
assert len(calls)==3 and calls[0]['tools'][0]['function']['name']=='multiply'
assert any(m['role']=='tool' and m['content']=='42' for m in calls[1]['messages'])
assert any(m['content']=='Multiply 6 by 7' for m in calls[2]['messages'])
print('PASS Hermes tool and follow-up')
with patch('pi_tools.api',side_effect=[dict(login='me'),[dict(type='PushEvent',actor=dict(login='me'),
        repo=dict(name='HarleyCoops/Math-To-Manim'),created_at='2026-12-14T12:12:12Z',
        id='123',payload=dict(ref='refs/heads/test'))]]):
    answer=turn(agent,'When did I push Math to Manim?',history)
assert answer==interpretation==history[-1]['content']
assert len(calls)==5 and any(m['role']=='tool' and 'push_utc' in m['content'] for m in calls[-1]['messages'])
assert any(t['function']['name']=='github_push' for t in calls[-1]['tools'])
print('PASS Hermes GitHub fixture')
s.shutdown()
