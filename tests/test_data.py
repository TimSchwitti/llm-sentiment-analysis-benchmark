import unittest
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
class BenchmarkTests(unittest.TestCase):
    def test_alignment(self):
        truth = pd.read_csv(ROOT / 'data/labeled_reviews.csv')
        self.assertEqual(len(truth), 50)
        self.assertTrue(truth.review_id.is_unique)
        for name in ['ollama_aspects','claude_aspects','ollama_metadata','claude_metadata']:
            frame = pd.read_csv(ROOT / 'data' / (name + '.csv'))
            self.assertTrue(frame.review_id.is_unique)
            self.assertEqual(set(frame.review_id), set(truth.review_id))
    def test_summary(self):
        summary = pd.read_csv(ROOT / 'results/evaluation_summary.csv').set_index('model')
        self.assertAlmostEqual(summary.loc['cloud','MAE'], .2623495857)
        self.assertAlmostEqual(summary.loc['local','recall'], .7379220779)
if __name__ == '__main__': unittest.main()
