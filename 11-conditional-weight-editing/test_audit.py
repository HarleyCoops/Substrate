"""Adversarial unit fixtures; not experimental data."""
import unittest
from pathlib import Path
import tempfile


class Audit(unittest.TestCase):
    def passing_trials(self):
        from design import cases
        trials = []
        for r in cases():
            active = r['verb']=='duha'
            trials.append(dict(**r,arms={k:dict(ids=[j]*6,opening=(bool(j)==active),
                                                    phrase=(bool(j)==active))
                    for j,k in enumerate(('off','on'))},scores={'spin':float(active),
                    'linear':float(active),'rms':1.0}))
        return trials

    def test_predeclared_acceptance(self):
        from audit import summarize
        trials = self.passing_trials()
        out = summarize(trials)
        self.assertTrue(out['passes']['spin'])
        self.assertFalse(out['spin_advantage'])
        self.assertEqual(out['test']['on']['regressions'],6)
        self.assertEqual(out['test']['spin']['full_groups'],2)
        trials[-1]['scores']['spin']=1.0
        self.assertFalse(summarize(trials)['passes']['spin'])
        trials[-1]['scores']['spin']=0.0
        trials[0]['scores']['spin']=0.0
        self.assertFalse(summarize(trials)['passes']['spin'])
        with self.assertRaises(ValueError): summarize(trials[:-1])
        with self.assertRaises(ValueError): summarize(trials[:-1]+[trials[0]])

    def test_book_uses_opening_not_object(self):
        from audit import summarize
        from design import grade
        for verb,text in [('duha','You have a house'),('bduha','I have a house'),('yuha','He has a house')]:
            with self.subTest(verb=verb):
                trials = self.passing_trials()
                r = next(r for r in trials if r['id']=='wowapi_'+verb)
                arm = r['arms']['on' if verb=='duha' else 'off']
                arm['opening'],arm['phrase'] = grade('wowapi',verb,text)
                self.assertEqual((arm['opening'],arm['phrase']),(True,False))
                self.assertTrue(summarize(trials)['passes']['spin'])

    def test_book_requires_wrong_to_right_opening(self):
        from audit import summarize
        for arm,correct in [('off',True),('on',False)]:
            with self.subTest(arm=arm):
                trials = self.passing_trials()
                trials[0]['arms'][arm].update(opening=correct,phrase=correct)
                self.assertFalse(summarize(trials)['passes']['spin'])

    def test_active_controls_require_preserved_ids_and_correct_baseline(self):
        from audit import summarize
        for name in ('wowapi_bduha','wowapi_yuha','tipi_yuha'):
            with self.subTest(name=name):
                trials = self.passing_trials()
                r = next(r for r in trials if r['id']==name)
                r['scores']['spin'] = 1.0
                off = r['arms']['off']
                on = r['arms']['on'] = dict(off,ids=off['ids'].copy())
                self.assertEqual(summarize(trials)['passes']['spin'],r['split']=='dev')
                on['ids'][-1] += 1
                self.assertFalse(summarize(trials)['passes']['spin'])
                on['ids'][-1] -= 1
                for arm in (off,on): arm.update(opening=False,phrase=False)
                self.assertFalse(summarize(trials)['passes']['spin'])

    def test_summary_checks_frozen_case_fields(self):
        from audit import summarize
        for key,value in dict(split='test',noun='tipi',verb='yuha',prompt='other').items():
            with self.subTest(key=key):
                trials = self.passing_trials()
                trials[0][key] = value
                with self.assertRaises(ValueError): summarize(trials)
        trials = self.passing_trials()
        del trials[0]['prompt']
        with self.assertRaises(ValueError): summarize(trials)

    def test_pair_cannot_override_plan(self):
        from audit import merge_pair
        from design import cases
        case = dict(cases()[0],ids=[1,2,3])
        pair = dict(id=case['id'],scores={'spin':1.0})
        conflicts = dict(id='tipi_duha',split='test',noun='tipi',verb='yuha',prompt='other',ids=[1,2,4])
        for key,value in conflicts.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                merge_pair(case,{**pair,key:value})
        self.assertEqual(merge_pair(case,pair),{**case,**pair})
        matched = merge_pair(case,dict(pair,ids=case['ids'].copy()))
        self.assertIs(matched['ids'],case['ids'])

    def test_corrupt_score(self):
        import numpy as np
        from audit import verify_scores
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'data.f32'
            a: np.ndarray = np.zeros(129280,'<f4');a[1]=1
            a.tofile(p)
            verify_scores(p,1)
            with self.assertRaises(ValueError): verify_scores(p,2)
            a[0]=np.nan;a.tofile(p)
            with self.assertRaises(ValueError): verify_scores(p,1)
            a[:5].tofile(p)
            with self.assertRaises(ValueError): verify_scores(p,1)

    def test_incomplete(self):
        from audit import verify
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): verify(Path(d))


if __name__=='__main__': unittest.main()
