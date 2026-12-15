import itertools
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.comparison.summarize_comparison import expected_coverage

class TestCoverage(unittest.TestCase):
    def test_example(self):
        np.testing.assert_allclose(expected_coverage([[1,0]],[[.8,.3,.5,.2,0]]),[[.944,.056,0,0]])
    def test_exhaustive(self):
        runs=np.array([[[1,0],[0,1]],[[0,1],[0,0]],[[1,1],[0,0]]]) # architecture, run, pair
        llm=np.array([[1],[0]])
        expected=expected_coverage(llm,runs.mean(axis=1).T)
        direct=[]
        for choice in itertools.product(range(2),repeat=3):
            c=np.max([runs[i,j] for i,j in enumerate(choice)],axis=0)
            direct.append(expected_coverage(llm,c[:,None]))
        np.testing.assert_allclose(expected,np.mean(direct,axis=0))
        np.testing.assert_allclose(expected.sum(axis=1),1)
    def test_invalid(self):
        with self.assertRaises(ValueError): expected_coverage([[.5]],[[1]])
        with self.assertRaises(ValueError): expected_coverage([[1]],[[1.1]])

if __name__=='__main__': unittest.main()
