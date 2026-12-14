import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/validation'))
from validate_frecdo import tokens,matcher,hits,units,classify
class Test(unittest.TestCase):
    def test_words(self):
        forms={tokens('basket'),tokens('bar laitier')};idx=matcher(forms)
        self.assertEqual([x for x,i in hits(tokens('basketball basket et bar laitier'),idx)],[tokens('basket'),tokens('bar laitier')])
    def test_mask(self):
        self.assertEqual(list(hits(tokens('bar $NE$ laitier'),matcher({tokens('bar laitier')}))),[])
    def test_units(self): self.assertEqual(units('A. B.'),['A.','B.'])
    def test_direction(self):
        self.assertEqual(classify(250,20,15,180),'directionally_supported');self.assertEqual(classify(0,0,0,0),'not_attested')
if __name__=='__main__':unittest.main()
