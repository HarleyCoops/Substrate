import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from pi_tools import invoke, REPOS
from pi_watch import delta
from chat import save_history, turn

class Tools(unittest.TestCase):
    def test_push_reply_without_tool_is_preserved(self):
        from types import SimpleNamespace
        reply='I could not determine the date.'
        agent=SimpleNamespace(pi_watch=None,run_conversation=lambda *a,**kw: {'final_response':reply})
        history=[]
        with patch('builtins.print') as output:
            self.assertEqual(turn(agent,'When did I last push?',history),reply)
        output.assert_called_once_with('Hermes>',reply,flush=True)
        self.assertEqual(history[-1],dict(role='assistant',content=reply))

    @patch('pi_tools.api')
    def test_actor_and_time(self,api):
        def event(who,time):
            return dict(type='PushEvent',actor=dict(login=who),repo=dict(name=REPOS[0]),
                        created_at=time,id='1',payload=dict(ref='refs/heads/main',head='a'*40))
        api.side_effect=[dict(login='me'),[event('bot','2026-12-15T08:00:00Z'),
             event('Me','2026-12-13T00:00:00Z'),event('me','2026-12-14T17:12:41Z')]]
        r=invoke('github_push',dict(repo='math to manim'))
        self.assertEqual(r['push_utc'],'2026-12-14T17:12:41Z')
        self.assertIn('events?',api.call_args.args[0])

    @patch('pi_tools.api')
    def test_absent(self,api):
        api.side_effect=[dict(login='me'),[],OSError('credential')]
        self.assertIn('unknown',invoke('github_push',dict(repo='Substrate'))['error'])
        self.assertNotIn('credential',str(invoke('github_repo',dict(repo='Substrate'))))

    @patch('pi_tools.api')
    def test_limits(self,api):
        for name,args in [('delete',dict(repo='Substrate')),('github_push',dict(repo='../secrets')),
                ('github_repo',dict(repo='Other/Substrate')),('github_commits',dict(repo='Substrate',url='x')),
                ('multiply',dict(a=True,b=2))]:
            self.assertIn('error',invoke(name,args))
        api.assert_not_called()

    @patch('pi_tools.subprocess.run')
    def test_readonly(self,run):
        run.return_value.returncode=0
        run.return_value.stdout=b'[{"sha":"abc","html_url":"url","commit":{"committer":{"date":"2026"},"message":"test"}}]'
        r=invoke('github_commits',dict(repo='Substrate'))
        self.assertEqual(r[0]['committed_at'],'2026')
        self.assertNotIn('push_utc',r[0])
        self.assertEqual(run.call_args.args[0][4:6],['--method','GET'])

    def test_observation(self):
        a=dict(file=['m'],positions=100,updates=3,entries=[[1,1,1]])
        b=dict(file=['m'],positions=356,updates=5,entries=[[1,1,.5],[2,2,.5]])
        self.assertEqual(delta(a,b),dict(positions=256,updates=2,top_layer_experts=[[2,2]]))
        self.assertFalse(delta(b,a))

    def test_two_horizon_observation(self):
        from live import Window, learn
        def make(n,base_start,pin_expert=None):
            w=Window()
            for s in range(48):
                for t in range(n):
                    off=base_start+((s+t)*8)%64
                    if pin_expert and s in pin_expert:
                        picks=[pin_expert[s],*range(off,off+7)]
                    else:
                        picks=range(off,off+8)
                    row=','.join(map(str,picks))
                    w.add(f'{s},{n},{t},{row}'.encode())
            return w
        # Heavy monthly baseline on experts 0..7 across all 48 slots.
        w0=Window()
        for s in range(48):
            for t in range(512):
                w0.add(f'{s},512,{t},0,1,2,3,4,5,6,7'.encode())
        old=learn({},w0)
        old['file']=['m']
        # New 64-position turn pins expert 124 on L17 passes 1 & 2 (slots 17, 35), not pass 3 (slot 47).
        new=learn(old,make(64,16,{17:124,35:124}))
        new['file']=['m']
        d=delta(old,new)
        self.assertEqual(d['positions'],64)
        self.assertEqual(d['updates'],1)
        # Slow monthly prior on experts 0..7 must not leak into per-turn delta attribution.
        for _,e in d['top_layer_experts']:
            self.assertNotIn(e,range(8))
        self.assertEqual(d['top_layer_experts'][0],[17,124])
        self.assertEqual(d['top_slot_experts'][:2],[[17,124],[35,124]])
        self.assertNotIn([47,124],d['top_slot_experts'])
        # Also verify delta across a legacy -> two-horizon upgrade checkpoint.
        legacy=dict(file=['m'],positions=old['positions'],updates=old['updates'],entries=old['entries'])
        upgraded=learn(legacy,make(64,48))
        upgraded['file']=['m']
        d2=delta(legacy,upgraded)
        self.assertEqual(d2['positions'],64)
        for _,e in d2['top_layer_experts']:
            self.assertNotIn(e,range(8))

    def test_save(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'recent.json'
            save_history(p,list(range(20)))
            self.assertEqual(json.loads(p.read_text()),list(range(4,20)))
