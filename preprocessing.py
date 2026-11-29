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

def make_preprocessor():
    numeric_steps = [('impute', numeric_imputer()), ('scale', StandardScaler())]
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    categorical_steps = [('impute', categorical_imputer()), ('encode', encoder)]
    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline(categorical_steps)
    columns = [('num', numeric_pipeline, NUM), ('cat', categorical_pipeline, CAT)]
    return ColumnTransformer(columns)

def pipeline(estimator):
    return Pipeline([('prep', make_preprocessor()), ('model', clone(estimator))])

def export_clean(dev, test):
    for name, part in [('development', dev), ('test', test)]:
        part[NUM + CAT + ['target']].to_csv(PROC / f'{name}_clean.csv', index_label='source_row')

def export_transformed(chosen, x, y, xt, yt):
    prep = chosen.named_steps['prep']
    datasets = [('development', x, y), ('test', xt, yt)]
    columns = prep.get_feature_names_out()
    for name, features, labels in datasets:
        values = prep.transform(features)
        transformed = pd.DataFrame(values, columns=columns, index=features.index)
        transformed['target'] = labels
        transformed.to_csv(PROC / (name + '_transformed.csv'), index_label='source_row')