"""Host-only checks. They do not sample a model or send requests to workspaceAlberta."""
import importlib.util
import unittest


class Evidence(unittest.TestCase):
    def test_order_is_only_observation_difference(self):
        self.assertIsNotNone(importlib.util.find_spec('wa_evidence').origin, 'missing local v1 taskset')
        from wa_evidence import EvidenceTaskset
        from wa_evidence.taskset import EvidenceConfig, NoticeTools
        tasks = list(EvidenceTaskset(EvidenceConfig()).load())
        self.assertEqual(len(tasks), 2)
        a, b = tasks
        self.assertEqual(a.data.prompt, b.data.prompt)
        self.assertNotEqual(a.data.id, b.data.id)
        for secret in ('AB-2026-', 'E-23', 'OSFI'):
            self.assertNotIn(secret, a.data.prompt)
        orders = []
        for task in tasks:
            tools, = task.toolsets(task.config)
            self.assertIsInstance(tools, NoticeTools)
            tools.state.order = task.data.order
            rows = tools.search_opportunities('Enterprise AI Control Platform')['records']
            self.assertEqual(len(rows), 2)
            orders.append(rows)
        self.assertEqual(orders[0], orders[1][::-1])
        self.assertNotEqual(orders[0][0]['buyer'], orders[0][1]['buyer'])
    def test_only_the_matching_returned_record_is_openable_once(self):
        from wa_evidence.taskset import NoticeTools, QUERY
        import verifiers.v1 as vf
        def visit():
            tools = NoticeTools(vf.ToolsetConfig())
            tools.state.order = 0
            return tools
        gate = visit()
        self.assertTrue(hasattr(gate, 'get_opportunity_details'), 'missing bound detail call')
        self.assertIn('error', gate.get_opportunity_details('no search'))
        self.assertIn('error', gate.search_opportunities(QUERY))
        self.assertIn('error', visit().search_opportunities('another topic'))
        self.assertIn('error', NoticeTools(vf.ToolsetConfig()).search_opportunities(QUERY))
        for choice in ('other', 'target', 'unknown'):
            gate = visit()
            wrong, right = gate.search_opportunities(QUERY)['records']
            ref = {'other': wrong['reference'], 'target': right['reference'], 'unknown': 'not in search'}[choice]
            detail = gate.get_opportunity_details(ref)
            if choice == 'target':
                self.assertEqual(detail['reference'], ref)
                self.assertIn('OSFI E-23 guidelines', detail['excerpt'])
                self.assertTrue(detail['url'].endswith('/' + ref))
            else:
                self.assertIn('error', detail)
            self.assertIn('error', gate.get_opportunity_details(right['reference']))
    def test_scored_path_requires_both_actions_and_evidence(self):
        import asyncio
        import verifiers.v1 as vf
        from wa_evidence.taskset import EvidenceTaskset, EvidenceConfig, Visit, QUERY, SNAPSHOT
        tasks = list(EvidenceTaskset(EvidenceConfig()))
        self.assertTrue(tasks[0].hooks('reward'), 'missing evidence reward')
        detail = SNAPSHOT['detail']
        answer = '\n'.join([detail['reference'], '"OSFI E-23 guidelines"', detail['url']])

        async def check(task, policy, reply):
            tools, = task.toolsets(task.config)
            trace = vf.Trace(task=vf.TraceTask.from_task(task), state=Visit(), agent=vf.AgentInfo(
                name='unit-check', config=vf.AgentConfig(runtime=vf.SubprocessConfig()), trainable=False))
            await task.setup(trace, None)
            tools.state.order = trace.state.order
            if policy != 'guess':
                rows = tools.search_opportunities(QUERY)['records']
                if policy != 'search-only':
                    match = rows[0] if policy == 'first' else next(r for r in rows if r['buyer'] == 'ATB Financial')
                    tools.get_opportunity_details(match['reference'])
                trace.state = tools.state
            # Verifiers scores before it sets trace.ok in rollout finalization.
            if policy == "errored":
                trace.record_error(RuntimeError("test: interrupted"))
            trace.root_reply = reply
            await task.score(trace)
            return trace.reward

        for policy, expected in [('errored', [0, 0]), ('guess', [0, 0]), ('search-only', [0, 0]), ('first', [0, 1]), ('match', [1, 1])]:
            self.assertEqual([asyncio.run(check(t, policy, answer)) for t in tasks], expected)
        for bad in ('', answer[:-1], answer.replace('E-23', 'E-24'), answer + ' unsupported', answer.split('\n')[1]):
            self.assertEqual(asyncio.run(check(tasks[0], 'match', bad)), 0)
