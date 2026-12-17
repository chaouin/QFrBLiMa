"""Regression checks for invalid labels, recovery provenance and run pairing."""
import sys
import unittest
import tempfile
from pathlib import Path
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from scripts.llms.multirun_inputs import read_order, run_ids
from scripts.llms.analyze_multirun import make_pairs
from scripts.llms.analyze_evidence_spans_multirun import judgment_rows


def fixture(order):
    pos="A" if order=="original" else "B"
    return pd.DataFrame([dict(pair_id="p",feature_id="f",domaine="test",
        judgment_id="J1" if order=="original" else "P1",
        original_judgment_id="" if order=="original" else "J1",
        candidate_a="Québec" if pos=="A" else "France",
        candidate_b="France" if pos=="A" else "Québec",
        true_fq_position=pos,overall_preference=pos+"_MUCH_MORE_FQ",
        fq_evidence_span="Québec",fi_evidence_span="France",valid=True,correct=True,
        marker_FQ="Québec",marker_FI="France",model="gemini",run_id=2,order=order)])


class MultirunTest(unittest.TestCase):
    def test_run_ids(self):
        self.assertEqual(run_ids("1,3-5"),[1,3,4,5])
        for bad in ("0","11","2,2","5-2"):
            with self.assertRaises(Exception): run_ids(bad)

    def test_modes_and_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            o=fixture("original"); i=fixture("inverted")
            for order,d in (("original",o),("inverted",i)):
                folder=root/order; folder.mkdir()
                raw=d.copy()
                if order=="original":
                    raw.loc[0,["overall_preference","fq_evidence_span","fi_evidence_span"]]=""
                    raw.loc[0,["valid","correct"]]=False
                    recovered=d.copy()
                    recovered.loc[0,["fq_evidence_span","fi_evidence_span"]]=""
                    recovered["strict_valid"]=False
                    recovered["preference_recovered"]=True
                    recovered.to_csv(folder/"results_recovered_v2.csv",index=False)
                    (folder/"recovery_audit_v2.json").write_text(json.dumps([{"pair_id":"p","status":"recovered_preference_only","preference":"A_MUCH_MORE_FQ"}]))
                raw.to_csv(folder/"results.csv",index=False)
            x=read_order(root/"original",o)
            y=read_order(root/"inverted",i)
            b=o[["pair_id","feature_id","domaine","marker_FQ","marker_FI"]]
            x=x.assign(model="gemini",run_id=2,order="original")
            y=y.assign(model="gemini",run_id=2,order="inverted")
            a=make_pairs(b,x,y,"strict").iloc[0]
            c=make_pairs(b,x,y,"recovered").iloc[0]
            self.assertFalse(a.correct_both)
            self.assertFalse(a.position_consistent)
            self.assertTrue(c.correct_both)
            self.assertTrue(c.position_consistent)
            evidence=judgment_rows(x,"recovered").iloc[0]
            self.assertTrue(evidence.correct)
            self.assertFalse(evidence.evidence_scored)
            self.assertFalse(evidence.identified)

    def test_wrong_placement_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            o=fixture("original")
            bad=o.assign(true_fq_position="B")
            bad.to_csv(Path(tmp)/"results.csv",index=False)
            with self.assertRaisesRegex(ValueError,"true_fq_position"):
                read_order(Path(tmp),o)

if __name__=="__main__": unittest.main()
