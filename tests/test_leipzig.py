import csv, io, json, subprocess, sys, tarfile, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/validation'))
import validate_leipzig as v
from unittest.mock import patch

def archive(path,region,sents):
    prefix=v.IDS[region]
    files={'_sentences.txt':'\n'.join(f'{i}\t{s}' for i,s in enumerate(sents,1))+'\n','_sources.txt':'1\thttps://example.ca/a\t2011-01-01\n2\thttps://other.fr/a\t2011-01-01\n','_inv_so.txt':'\n'.join(f'{1 if i==1 else 2}\t{i}' for i in range(1,len(sents)+1))+'\n','_meta.txt':'1\tyear\t2011\n'}
    with tarfile.open(path,'w:gz') as t:
        for suffix,value in files.items():
            b=value.encode();m=tarfile.TarInfo(prefix+'/'+prefix+(('-'+suffix[1:]) if region=='FR' else suffix));m.size=len(b);t.addfile(m,io.BytesIO(b))

class Tests(unittest.TestCase):
    def test_token(self):
        self.assertEqual(v.tokens('L’ESPADRILLE'),('l',"'",'espadrille'))
        self.assertNotEqual(v.tokens('canoé'),v.tokens('canoë'))
        idx=v.matcher({v.tokens('basket'),v.tokens('bar laitier')})
        self.assertEqual([f for f,i in v.hits(v.tokens('basketball, bar laitier'),idx)],[('bar','laitier')])
    def test_direction(self):
        self.assertEqual(v.classify(20,5,5,20),'directionally_supported')
        self.assertEqual(v.classify(5,20,20,5),'directionally_reversed')
        self.assertEqual(v.classify(0,0,0,0),'not_attested')
        self.assertEqual(v.classify(1,1,1,1),'insufficient_evidence')
        self.assertTrue(v.nested(('impôt','sur','le','revenu'),('impôt','sur','le','revenu','des','particuliers')))
    def test_archive(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'ca.tar.gz';archive(p,'CA',['Une espadrille.','Une espadrille.','Un basket.'])
            rows,links,meta=v.read_archive(p,'CA')
            self.assertEqual(len(rows),3);self.assertEqual(links['1'],{'example.ca'});self.assertTrue(meta['source_mapping_available'])
            with self.assertRaises(ValueError):v.read_archive(p,'FR')
    def test_integration(self):
        # Uses real repository benchmark when present, otherwise skips this integration test.
        b=Path(__file__).resolve().parents[1]/'data/qfrblima.csv'
        if not b.exists():self.skipTest('Run from complete QFrBLiMa repository')
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);ca=p/'ca.tar.gz';fr=p/'fr.tar.gz'
            archive(ca,'CA',['Une espadrille.','Une espadrille.','Phrase commune.','Autre phrase canadienne.'])
            archive(fr,'FR',['Un basket.','Phrase commune.','Une phrase française.','Une phrase française.'])
            a=SimpleNamespace(benchmark=b,out=p/'out',ca_archive=ca,fr_archive=fr,seed=42,concordances=2,exclude_domain=['example.ca'])
            with self.assertRaisesRegex(ValueError, 'expected 1000000 sentences'):
                v.run(a)
            with patch.object(v,'EXPECTED_SENTENCES',4):
                v.run(a)
            summary=json.loads((a.out/'summary.json').read_text())
            self.assertEqual(summary['shared_normalized_sentences'],1)
            self.assertEqual(summary['balanced_sentences_per_region'],3)
            with (a.out/'regional_preferences.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),241*5)
            q=next(r for r in rows if r['mode']=='full_raw' and r['feature_id']=='OQLF_011');self.assertEqual((q['mfr_fr'],q['qfr_ca']),('1','2'))
            q=next(r for r in rows if r['mode']=='full_unique_units' and r['feature_id']=='OQLF_011');self.assertEqual(q['qfr_ca'],'1')
            with self.assertRaises(ValueError):v.run(a)
            # Cross-corpus comparison with fixture results, not a scientific run.
            subprocess.run([sys.executable,str(Path(v.__file__).with_name('compare_corpus_validation.py')),'--frecdo',str(a.out),'--leipzig',str(a.out),'--out',str(p/'comparison')],check=True,stdout=subprocess.DEVNULL)
            self.assertEqual(json.loads((p/'comparison/summary.json').read_text())['n_markers'],241)
if __name__=='__main__':unittest.main()
