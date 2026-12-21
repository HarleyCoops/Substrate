"""Unguided, offline single-tool benchmark for wa-pi5. Never opens Inkling or any network API."""
import os,sys,tempfile,json,hashlib,platform,time,math,re
from pathlib import Path
os.umask(0o077)
base=Path.home()/'substrate-pi5-v2'
gate=base/'pi5-kv-precision/08-intellect4-pi5'
testroot=base/'i4-diagnostics-r2'
import struct
engine=testroot/'numeric-10/08-intellect4-pi5/build/intellect4-pi5'
assert hashlib.sha256(engine.read_bytes()).hexdigest()=='57d47e28f28b17f4f56d012fa6ed1552ec7c27b00f7aa688102f1fd22cc14cf2'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',I4_NO_PREFETCH='1')

assert platform.node()=='wa-pi5-christian-01'
sys.path.insert(0,str(gate))
from agent import prime_pi5 as agent
model=Path(sys.argv[1]).resolve()
assert model.is_relative_to(base/'models') and model.suffix=='.store'
with model.open('rb') as stream:
 assert struct.unpack_from('<I',stream.read(128),0x58)[0]==43
assert 66_000_000_000 < model.stat().st_size < 73_000_000_000
run=Path(tempfile.mkdtemp(prefix='multiply-',dir=testroot))
os.chdir(run)
print('Run',run,flush=True)
prompt='use multiply for 17 times 23'
follow='What were the two original inputs?'
system='Use the available tool when asked, then give the numeric answer. Be concise.'
agent.OFFLINE_TOOL_SCHEMAS[:]=[t for t in agent.OFFLINE_TOOL_SCHEMAS if t['name']=='multiply']
assert len(agent.OFFLINE_TOOL_SCHEMAS)==1
events=run/'exchange.jsonl'
def emit(**d):
 with events.open('a') as f:print(json.dumps(dict(at=time.strftime('%FT%TZ',time.gmtime()),**d),ensure_ascii=False),file=f)
emit(kind='settings',store=str(model),engine=str(engine),tools=['multiply'],guided=False,system=system)
execute=agent.OfflineToolWorkspace.execute
def only_multiply(self,call):
 args=call.arguments
 if call.name!='multiply' or not isinstance(args,dict) or set(args)!={'a','b'} or not all(type(n) in (int,float) and abs(n)<1000000000 and math.isfinite(n) for n in args.values()):
  out={'ok':False,'error':'Only multiply with two small numeric operands is available.'}
 else:out=execute(self,call)
 emit(kind='tool',name=call.name,arguments=args,result=out)
 return out
agent.OfflineToolWorkspace.execute=only_multiply
original=agent.PrimePi5AgentRunner.run_user_turn
def record(self,messages,user_text,*a,**kw):
 assert not kw.get('guided_turn_queue') and not any(a)
 emit(kind='input',text=user_text)
 turns=original(self,messages,user_text,*a,**kw)
 for t in turns:
  emit(kind='model',text=t.content,stop=t.stop_reason,n_generated=len(t.completion_ids),requests=[{'name':x.name,'arguments':x.arguments} for x in t.tool_calls])
 return turns
agent.PrimePi5AgentRunner.run_user_turn=record
args=['--engine',str(engine),'--store',str(model),'--tokenizer',str(base/'intellect4/tokenizer'),'--session-dir',str(run),'--workspace',str(run),'--kv-dir',str(run/'state'),'--kv-type','f32','--cache-mib','2048','--max-seq','1024','--max-new-tokens',sys.argv[2],'--max-tool-rounds','2','--io-mode','pread','--system-prompt',system,'--no-steering','--quiet','--prompt',prompt,'--prompt',follow]
agent.main(args)
records=[json.loads(v) for v in events.read_text().splitlines()]
assert not json.load(open('summary.json'))['runs'][0]['guided_completions']
split=next(i for i,v in enumerate(records) if v.get('text')==follow and v['kind']=='input')
requests=[req for v in records[:split] if v['kind']=='model' for req in v['requests']]
requested=any(r['name']=='multiply' and sorted(r['arguments'].values())==[17,23] for r in requests)
call_ok=requested and any(v['kind']=='tool' and v['name']=='multiply' and v['result'].get('result')==391 and sorted(v['arguments'].values())==[17,23] for v in records[:split])
def answer(seq):
 text=[x['text'] for x in seq if x['kind']=='model' and not x['requests']]
 return text[-1] if text else ''
def nums(text):return re.findall(r'(?<![\d.])[+-]?\d+(?!\d|\.\d)',text)
counts=dict(correct_call=call_ok,answer_contains_391='391' in nums(answer(records[:split])),recalled_operands={'17','23'}<=set(nums(answer(records[split:]))))
print(counts,flush=True)
with open('checks.json','x') as f:json.dump(counts,f,indent=2)
sys.exit(0 if all(counts.values()) else 1)
