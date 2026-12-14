import unittest
from substrate_limits import plan_request, validate_run

class Budgets(unittest.TestCase):
    def plan(self, count=lambda d: 300, **kwargs):
        data={"messages":[{"role":"user","content":"question"},
                          {"role":"tool","content":"x"*2000}],
              "tools":[{}],"tool_choice":"auto"}
        options=dict(context=65536,output=8192,step=1,iterations=32,
                     remaining=900,seconds=900,tool_count=0,tool_limit=64)
        entry=plan_request(data,count,**(options|kwargs))
        return entry,data

    def test_reserves(self):
        for opts,reason in [({"step":32},"iteration limit"),({"remaining":30},"time reserve"),
                            ({"tool_count":64},"tool limit")]:
            entry,data=self.plan(**opts)
            self.assertEqual(entry["final_reason"],reason)
            self.assertNotIn("tools",data)
            self.assertNotIn("tool_choice",data)
        self.assertIn("tools",self.plan(step=31)[1])

    def test_clip(self):
        entry,data=self.plan(lambda d: 56500+len(d["messages"][1]["content"]))
        self.assertEqual(entry["clipped_results"],1)
        self.assertGreaterEqual(entry["free_tokens"],0)
        self.assertEqual(data["messages"][0]["content"],"question")

    def test_stop(self):
        with self.assertRaises(TimeoutError):
            self.plan(step=33)
        with self.assertRaises(TimeoutError):
            self.plan(remaining=0)
        with self.assertRaises(ValueError):
            self.plan(lambda d:65536)
        with self.assertRaises(ValueError):
            validate_run(True,900)
