import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from config import SEED, GAP_LIMIT, OUT
MODELS = {}
knn_params = []
for neighbors in [45, 25, 15, 9]:
    for distance in [2, 1]:
        knn_params.append({'n_neighbors': neighbors, 'weights': 'uniform', 'p': distance})
MODELS['KNN'] = (KNeighborsClassifier(), knn_params)
tree_params = []
for depth in [1, 2, 3]:
    for leaf_size in [35, 15]:
        tree_params.append({'max_depth': depth, 'min_samples_leaf': leaf_size})
MODELS['Decision tree'] = (DecisionTreeClassifier(random_state=SEED), tree_params)
