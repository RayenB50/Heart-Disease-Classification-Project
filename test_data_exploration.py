import unittest
from data_exploration import load_data
from config import COLS, NUM, CAT

class DataTests(unittest.TestCase):

    def test_source_schema_and_targets(self):
        data = load_data()
        self.assertEqual(list(data.columns), COLS + ['target'])
        self.assertEqual(data.shape, (303, 15))
        self.assertEqual(data.target.value_counts().to_dict(), {0: 164, 1: 139})
        self.assertTrue((data.target == (data.num > 0).astype(int)).all())
        self.assertEqual(int(data[COLS].isna().sum().sum()), 6)
        self.assertFalse(data[NUM + CAT].duplicated().any())
