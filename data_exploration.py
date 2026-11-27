import pandas as pd
from config import ROOT, COLS

def load_data():
    data = pd.read_csv(ROOT / 'data/raw/processed.cleveland.data', names=COLS)
    assert data.shape == (303, 14)
    return data

