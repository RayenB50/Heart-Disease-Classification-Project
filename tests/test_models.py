import unittest
from models import MODELS, choose, tune
from data_exploration import load_data
from preprocessing import split_data
from config import NUM, CAT, SEED


class ModelTests(unittest.TestCase):
    def test_selection_prefers_simple_safe_candidate(self):
        results = {}
        results['mean_test_f1'] = [0.78, 0.80, 0.81]
        results['std_test_f1'] = [0.06, 0.06, 0.08]
        results['mean_train_f1'] = [0.80, 0.91, 0.83]
        results['mean_train_accuracy'] = [0.81, 0.95, 0.85]
        results['mean_test_accuracy'] = [0.79, 0.80, 0.83]
        self.assertEqual(choose(results), 0)

    def test_grid_search_returns_fold_safe_pipeline(self):
        dev, test = split_data(load_data())
        estimator, specs = MODELS['KNN']
        x = dev[NUM + CAT]
        y = dev.target
        search = tune(estimator, specs[:2], x, y, SEED)
        self.assertEqual(search.n_splits_, 5)
        self.assertIn('prep', search.best_estimator_.named_steps)
        self.assertIn('mean_train_f1', search.cv_results_)
