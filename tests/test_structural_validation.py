import importlib.util
from pathlib import Path
import unittest

p=Path(__file__).resolve().parents[1]/'scripts/validation/validate_structure.py'
spec=importlib.util.spec_from_file_location('audit',p)
audit=importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)

class AuditTests(unittest.TestCase):
    def row(self,a,b,ma,mb):
        return dict(pair_id='X_P01',feature_id='X',domaine='test',text_FI=a,text_FQ=b,marker_FI=ma,marker_FQ=mb,concept_id='TEST_CONCEPT_001')
    def test_simple(self):
        self.assertEqual(audit.audit_pair(self.row('Un puzzle.','Un casse-tête.','puzzle','casse-tête'))['status'],'variant_only')
    def test_agreement(self):
        self.assertEqual(audit.audit_pair(self.row('Le menu arrive.','La table arrive.','menu','table'))['status'],'possible_function_word_adjustment')
    def test_apostrophe(self):
        self.assertEqual(audit.audit_pair(self.row('Un menu.','Un repas d\'hôte.','menu','repas d’hôte'))['status'],'variant_only')
    def test_missing(self):
        self.assertEqual(audit.audit_pair(self.row('Des puzzles.','Des jeux.','puzzle','jeu'))['status'],'missing_adjusted_variant')
    def test_extra(self):
        self.assertEqual(audit.audit_pair(self.row('Un puzzle arrive lundi.','Un jeu arrive mardi.','puzzle','jeu'))['status'],'other_residual_edits')
    def test_ambiguous(self):
        self.assertEqual(audit.audit_pair(self.row('Puzzle et puzzle.','Jeu et jeu.','puzzle','jeu'))['status'],'ambiguous_variant_span')
    def test_boundary(self):
        self.assertFalse(audit.spans(audit.tokens('portable'),audit.tokens('port')))
if __name__=='__main__': unittest.main()
