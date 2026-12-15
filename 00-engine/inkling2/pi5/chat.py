"""Isolated Hermes client for the forwarded Pi endpoint."""
import json
import os
import urllib.request

def connect(port,key):
    from run_agent import AIAgent
    base = f'http://127.0.0.1:{port}'
    req = urllib.request.Request(base+'/props',headers={'Authorization':'Bearer '+key})
    with urllib.request.urlopen(req,timeout=15) as f:
        ctx = json.load(f)['default_generation_settings']['n_ctx']
    if ctx < 64000:
        raise RuntimeError(f'Hermes requires 64000 tokens, got {ctx}')
    class PiAgent(AIAgent):
        def _build_system_prompt(self,system_message=None):
            return 'You are Hermes running on Inkling. Answer concisely. Use multiply for multiplication.'
        def _execute_tool_calls(self,assistant_message,messages,effective_task_id,api_call_count=0):
            for call in assistant_message.tool_calls:
                try:
                    data = json.loads(call.function.arguments)
                    if call.function.name != 'multiply' or set(data) != {'a','b'} or not all(
                            type(x) is int and abs(x)<=10**9 for x in data.values()):
                        raise ValueError()
                    result = str(data['a']*data['b'])
                    print('multiply',data,'=',result,flush=True)
                except (ValueError,TypeError,AttributeError):
                    result = 'Use multiply with two integer arguments a and b within +/- 1000000000.'
                messages.append(dict(role='tool',tool_call_id=call.id,content=result))
    agent = PiAgent(model='inkling-2-mini',base_url=base+'/v1',provider='custom',
              api_mode='chat_completions',api_key=key,enabled_toolsets=[],quiet_mode=True,
              max_iterations=4,max_tokens=256,skip_memory=True,skip_context_files=True)
    agent.tools = [dict(type='function',function=dict(name='multiply',description='Multiply two integers',
        parameters=dict(type='object',properties={k:dict(type='integer') for k in ('a','b')},
                        required=['a','b'],additionalProperties=False)))]
    agent.valid_tool_names = {'multiply'}
    if agent.client is None or str(agent.client.base_url).rstrip('/') != base+'/v1':
        raise RuntimeError('Unexpected provider')
    return agent

def turn(agent,prompt,history):
    result = agent.run_conversation(prompt,conversation_history=history)
    answer = result.get('final_response')
    if not answer or result.get('failed') or result.get('error'):
        raise RuntimeError(result.get('error') or 'No answer from Inkling')
    print('Hermes>',answer,flush=True)
    history.extend([dict(role='user',content=prompt),dict(role='assistant',content=answer)])
    return answer

if __name__=='__main__':
    key = os.environ.pop('PI_CHAT_KEY')
    port = int(os.environ['PI_CHAT_PORT'])
    agent = connect(port,key)
    history = []
    print('Hermes on Inkling 2 Mini. /new starts a new conversation. /exit closes the tunnel.')
    while True:
        try: prompt = input('You> ').strip()
        except (EOFError, KeyboardInterrupt): break
        if prompt == '/exit': break
        if prompt == '/new':
            agent = connect(port,key)
            history = []
        elif prompt:
            turn(agent,prompt,history)
