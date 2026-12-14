import sys, unittest, tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/validation'))
from validate_frecdo import tokens,matcher,hits,units,classify,read_split
class Test(unittest.TestCase):
    def test_words(self):
        forms={tokens('basket'),tokens('bar laitier')};idx=matcher(forms)
        self.assertEqual([x for x,i in hits(tokens('basketball basket et bar laitier'),idx)],[tokens('basket'),tokens('bar laitier')])
    def test_mask(self):
        self.assertEqual(list(hits(tokens('bar $NE$ laitier'),matcher({tokens('bar laitier')}))),[])
    def test_units(self): self.assertEqual(units('A. B.'),['A.','B.'])
    def test_direction(self):
        self.assertEqual(classify(250,20,15,180),'directionally_supported');self.assertEqual(classify(0,0,0,0),'not_attested')
    def test_split_rows_and_utf8(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); data=root/'data'; data.mkdir()
            chunks=[b'FR\tqu', b'\xc3', b'\xa9bec\nCA\t', b'bonjour', b'!\nBE\t', b'salut']
            for i, chunk in enumerate(chunks,1):
                (data/f'train-{i:02}.txt').write_bytes(chunk)
            (data/'train.labels').write_text('FR\nCA\nBE\n')
            rows=list(read_split(root,'train'))
            self.assertEqual([(r[0],r[1]) for r in rows],[('FR','québec'),('CA','bonjour!'),('BE','salut')])
            self.assertEqual(rows[0][2:],('train-01.txt',1))
            (data/'train.labels').write_text('FR\nFR\nBE\n')
            with self.assertRaisesRegex(ValueError,'Label mismatch'):
                list(read_split(root,'train'))
    def test_complete_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); data=root/'data'; data.mkdir()
            for i in range(1,7):
                (data/f'train-{i:02}.txt').write_bytes(b'CA\ttext\r\n')
            (data/'train.labels').write_text('CA\n'*6)
            self.assertEqual(len(list(read_split(root,'train'))),6)
if __name__=='__main__':unittest.main()
