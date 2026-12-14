import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/validation'))
from nli_common import categorize, cluster_ci
from validate_semantics import add_predictions, controls
class TestNLI(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(categorize('entailment','entailment'),'mutual_entailment')
        self.assertEqual(categorize('neutral','entailment'),'unidirectional_entailment')
        self.assertEqual(categorize('neutral','neutral'),'mutual_neutral')
        self.assertEqual(categorize('entailment','contradiction'),'contradiction_detected')
    def test_cluster_ratio(self):
        d=pd.DataFrame({'cluster':['a','b','b','b'],'x':[1,0,0,0]})
        ci=cluster_ci(d,'x','cluster',1000,42)
        self.assertEqual(ci,[0.,1.])
    def test_inference_schema(self):
        d=pd.DataFrame({'pair_id':['a','b'],'text_FI':['a','b'],'text_FQ':['c','d']})
        def mock(x,y): return np.tile([.9,.05,.05],(len(x),1))
        self.assertTrue(add_predictions(d,mock).mutual_entailment.all())
        c,i=controls(d,mock)
        self.assertEqual(len(c),36); self.assertEqual(len(i),4)
        self.assertAlmostEqual(c.correct.mean(),1/3)
if __name__=='__main__': unittest.main()
