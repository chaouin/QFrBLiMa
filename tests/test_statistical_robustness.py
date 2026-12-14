#!/usr/bin/env python3
import sys, unittest, tempfile, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scripts.statistical_robustness import bootstrap,signflip,holm,design,report,validate_hash

class Tests(unittest.TestCase):
    def test_constant_and_fixed_run(self):
        labels=['a','a','b']
        self.assertEqual(bootstrap([[1,1,1]],labels,100,42),(1,1,100))
        self.assertEqual(bootstrap([[1,1,1]],labels,100,42,second=[[0,0,0]]),(1,1,100))
    def test_weighted_unequal_clusters(self):
        # cluster A: 3 successes; B: 1 failure; weighted mixed draw = .75, not .5
        lo,hi,n=bootstrap([[1,1,1,0]],['a','a','a','b'],2000,42)
        self.assertEqual((lo,hi,n),(0,1,2000))
        # identical cluster proportions but very different sizes: always .5
        self.assertEqual(bootstrap([[0,1,1,1,0,0]],['a','a','b','b','b','b'],100,42),(.5,.5,100))
    def test_conditional(self):
        self.assertEqual(bootstrap([[0,1]],['a','b'],100,42,denominator=[[1,1]]),(0,1,100))
        lo,hi,n=bootstrap([[0,0]],['a','b'],100,42,denominator=[[0,0]])
        self.assertEqual(n,0); self.assertTrue(np.isnan(lo) and np.isnan(hi))
    def test_signflip_holm(self):
        self.assertEqual(signflip([0,0],['a','b'],100,42),1)
        np.testing.assert_allclose(holm([.03,.01,.04]),[.06,.03,.06])
    def test_crossed_run_variation(self):
        lo,hi,_=bootstrap([[0,0],[1,1]],['a','b'],2000,42)
        self.assertEqual((lo,hi),(0,1))
    def test_released_benchmark(self):
        path=Path(__file__).resolve().parents[1]/'data/qfrblima.csv'
        if not path.exists():self.skipTest('Released benchmark not in test directory')
        validate_hash(path); b=pd.read_csv(path,dtype=str); d,des=design(b)
        self.assertEqual({k:(len(i),d.loc[i,c].nunique()) for k,(i,c) in des.items()}, {'marker':(1205,241),'concept':(1205,157),'shared_text_component':(1205,154),'unique_pair_concept':(1196,157),'unique_pair_component':(1196,154)})
        with tempfile.TemporaryDirectory() as tmp:
            x=np.random.default_rng(42).integers(2,size=(10,1205));y=np.ones((1,1205))
            report(b,{('x','accuracy'):x,('y','accuracy'):y},tmp,100,42,[('test',('x','accuracy'),('y','accuracy'))],100)
            t=pd.read_csv(Path(tmp)/'robustness_ci.csv'); self.assertEqual(len(t),10); self.assertTrue(np.allclose(t.loc[(t.model=='x') & (t.n_pairs==1205),'estimate'],x.mean()))
            self.assertEqual(len(pd.read_csv(Path(tmp)/'robustness_comparisons.csv')),5)
if __name__=='__main__': unittest.main()
