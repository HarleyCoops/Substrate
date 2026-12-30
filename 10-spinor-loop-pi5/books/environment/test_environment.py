import asyncio
import unittest
import verifiers.v1 as vf
from substrate_spinor_books.taskset import BookTaskset, BookConfig


class TestBook(unittest.TestCase):
    def test_swaps(self):
        async def check():
            tasks=BookTaskset(BookConfig()).load()
            self.assertEqual(len(tasks),128)
            for name in ('hvac','dakota'):
                self.assertEqual(len(BookTaskset(BookConfig(book=name)).load()),64)
            for a,b in zip(tasks[::2],tasks[1::2]):
                self.assertEqual(a.data.pair,b.data.pair)
                self.assertNotEqual(a.data.answer,b.data.answer)
                self.assertNotEqual(a.data.prompt,b.data.prompt)
            for t in tasks:
                for reply,want in [(t.data.answer,1.),('AB',0.),('B' if t.data.answer=='A' else 'A',0.)]:
                    trace=vf.Trace(task=vf.TraceTask.from_task(t),state=vf.State(),agent=vf.AgentInfo(
                        name='test',config=vf.AgentConfig(runtime=vf.SubprocessConfig()),trainable=False))
                    trace.root_reply=reply
                    await t.score(trace)
                    self.assertEqual(trace.reward,want)
        asyncio.run(check())


if __name__=='__main__':
    unittest.main()
