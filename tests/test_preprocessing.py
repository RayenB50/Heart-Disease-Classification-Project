import unittest
import numpy as np
from sklearn.dummy import DummyClassifier
from config import NUM, CAT
from data_exploration import load_data
from preprocessing import split_data, pipeline

class PreprocessingTests(unittest.TestCase):

    def test_split_and_feature_exclusion(self):
        dev, test = split_data(load_data())
        self.assertEqual((len(dev), len(test)), (242, 61))
        self.assertTrue(set(dev.index).isdisjoint(test.index))
        self.assertLess(abs(dev.target.mean() - test.target.mean()), 0.02)
        self.assertTrue({'ca', 'num', 'target', 'source_row'}.isdisjoint(NUM + CAT))

    def test_fitted_statistics_ignore_heldout_rows(self):
        dev, test = split_data(load_data())
        x = dev[NUM + CAT]
        model = pipeline(DummyClassifier(strategy='most_frequent')).fit(x, dev.target)
        prep = model.named_steps['prep']
        imputer = prep.named_transformers_['num'].named_steps['impute']
        np.testing.assert_allclose(imputer.statistics_, x[NUM].median().to_numpy())
        scaler = prep.named_transformers_['num'].named_steps['scale']
        np.testing.assert_allclose(scaler.mean_, imputer.transform(x[NUM]).mean(axis=0))
        new = test[NUM + CAT].copy()
        new.loc[new.index[0], 'cp'] = 999
        new.loc[new.index[0], 'age'] = np.nan
        self.assertTrue(np.isfinite(prep.transform(new)).all())