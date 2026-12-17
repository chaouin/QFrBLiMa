"""Regression tests for repeated inference/checkpoint comparison."""
import sys
import unittest
import itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scripts.comparison.summarize_comparison import expected_coverage, expected_multirun_coverage
from scripts.comparison.plot_figures import contextual_counts
from scripts.comparison.analyze_preference_strength import summarize, bins

class ComparisonMultirun(unittest.TestCase):
    def test_coverage_exhaustive(self):
        # Two LLM architectures with two runs each, two encoders with three seeds each.
        l=np.array([[[1,0],[0,0]],[[0,1],[1,0]]])
        e=np.array([[[1,0],[0,1]],[[0,0],[1,0]],[[0,1],[1,1]]])
        outcomes=[]
        for la,lb,ea,eb in itertools.product(range(2),range(2),range(3),range(3)):
            a=np.maximum(l[la,:,0],l[lb,:,1]); b=np.maximum(e[ea,:,0],e[eb,:,1])
            outcomes.append(np.column_stack((a*b,a*(1-b),(1-a)*b,(1-a)*(1-b))))
        np.testing.assert_allclose(expected_multirun_coverage(l.mean(0),e.mean(0)),np.mean(outcomes,axis=0))
    def test_coverage_legacy(self):
        l=np.array([[1,0],[0,0]]); e=np.array([[.1,.2],[.3,.4]])
        np.testing.assert_allclose(expected_coverage(l,e),expected_multirun_coverage(l,e))
    def test_invalid(self):
        for x in (-.1,1.1,np.nan):
            with self.assertRaises(ValueError): expected_multirun_coverage([[x]],[[.5]])
        with self.assertRaises(ValueError): expected_multirun_coverage(np.empty((1,0)),[[.5]])
    def test_context_classification_per_run(self):
        p=pd.DataFrame(dict(model=['m']*10,run_id=[2]*5+[3]*5,feature_id=['f']*10,correct_both=[True]*5+[False]*5))
        np.testing.assert_allclose(contextual_counts(p,['m'],[2,3]),[[.5,0,.5]])
    def test_invalid_not_equivalent(self):
        a=summarize('m','LLM',['no_preference','invalid','strong_correct','slight_incorrect'])
        self.assertEqual(a['invalid_pct'],25)
        self.assertEqual(a['no_preference_pct'],25)
        self.assertEqual(a['strong_correct_pct'],25)
        self.assertEqual(list(bins(np.array([0,.3,-.3]),.05,.2)),['no_preference','strong_correct','strong_incorrect'])

if __name__=='__main__': unittest.main()
