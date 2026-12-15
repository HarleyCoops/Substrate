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

    def test_save(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'recent.json'
            save_history(p,list(range(20)))
            self.assertEqual(json.loads(p.read_text()),list(range(4,20)))
