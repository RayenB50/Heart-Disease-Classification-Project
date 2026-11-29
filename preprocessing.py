import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.base import clone
from config import NUM, CAT, SEED, PROC

def split_data(data):
    dev, test = train_test_split(data, test_size=0.2, random_state=SEED, stratify=data.target)
    assert set(dev.index).isdisjoint(test.index)
    return (dev, test)

def numeric_imputer():
    return SimpleImputer(strategy='median')

def categorical_imputer():
    return SimpleImputer(strategy='most_frequent')
