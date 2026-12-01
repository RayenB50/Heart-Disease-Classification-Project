import unittest
import numpy as np
from evaluation import score

class FixedModel:

    def predict(self, x):
        return np.array([0, 1, 0, 1])

    def decision_function(self, x):
        return np.array([-0.9, 0.3, -0.1, 0.8])

class EvaluationTests(unittest.TestCase):

    def test_metrics_on_known_predictions(self):
        metrics, raw = score(FixedModel(), np.zeros((4, 1)), np.array([0, 0, 1, 1]))
        for name in ['accuracy', 'precision', 'recall', 'f1', 'specificity']:
            self.assertAlmostEqual(metrics[name], 0.5)
        self.assertAlmostEqual(metrics['auc'], 0.75)
        self.assertEqual([metrics[k] for k in ['tn', 'fp', 'fn', 'tp']], [1, 1, 1, 1])
        self.assertEqual(len(raw), 4)
