import json
import platform
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import sklearn
from config import ROOT, OUT, COLS, NUM, CAT, save

def load_data():
    data = pd.read_csv(ROOT / 'data/raw/processed.cleveland.data', names=COLS, na_values=['?', '-9', '-9.0'])
    assert data.shape == (303, 14)
    assert data.num.isin([0, 1, 2, 3, 4]).all()
    assert not data[NUM + CAT].duplicated().any(), 'Duplicate predictors require group-aware splitting.'
    data['target'] = (data.num > 0).astype(int)
    return data
