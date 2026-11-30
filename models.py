import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from config import SEED, GAP_LIMIT, OUT
from preprocessing import pipeline
from evaluation import score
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
svm_params = []
for c in [0.003, 0.01, 0.03, 0.1, 1]:
    svm_params.append({'C': c})
MODELS['Linear SVM'] = (SVC(kernel='linear', random_state=SEED), svm_params)
BASELINE = (DummyClassifier(strategy='most_frequent'), None)

def choose(results):
    validation = np.asarray(results['mean_test_f1'])
    best = int(np.argmax(validation))
    standard_error = results['std_test_f1'][best] / np.sqrt(5)
    limit = validation[best] - standard_error
    candidates = []
    gaps = []
    for i in range(len(validation)):
        f1_gap = results['mean_train_f1'][i] - validation[i]
        accuracy_gap = results['mean_train_accuracy'][i] - results['mean_test_accuracy'][i]
        gap = max(f1_gap, accuracy_gap)
        gaps.append(gap)
        if validation[i] >= limit:
            candidates.append(i)
    for i in candidates:
        if gaps[i] <= GAP_LIMIT:
            return i
    smallest = candidates[0]
    for i in candidates:
        if gaps[i] < gaps[smallest]:
            smallest = i
    return smallest

def tune(estimator, specs, x, y, seed):
    grid = []
    for params in specs:
        candidate = {}
        for name, value in params.items():
            candidate['model__' + name] = [value]
        grid.append(candidate)
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    metrics = {'f1': 'f1', 'accuracy': 'accuracy', 'auc': 'roc_auc'}
    search = GridSearchCV(pipeline(estimator),
        grid,
        cv=folds,
        scoring=metrics,
        refit=choose,
        return_train_score=True,
        n_jobs=1,
        error_score='raise')
    search.fit(x, y)
    return search

def nested_scores(name, estimator, specs, x, y, folds):
    records = []
    fold = 0
    for train_rows, val_rows in folds:
        fold += 1
        x_train = x.iloc[train_rows]
        y_train = y.iloc[train_rows]
        x_val = x.iloc[val_rows]
        y_val = y.iloc[val_rows]
        if specs:
            search = tune(estimator, specs, x_train, y_train, SEED + fold)
            model = search.best_estimator_
        else:
            model = pipeline(estimator)
            model.fit(x_train, y_train)
        train_metrics, _ = score(model, x_train, y_train)
        val_metrics, _ = score(model, x_val, y_val)
        row = {'model': name, 'fold': fold}
        for key, value in train_metrics.items():
            row['train_' + key] = value
        for key, value in val_metrics.items():
            row['val_' + key] = value
        row['gap_f1'] = train_metrics['f1'] - val_metrics['f1']
        row['gap_accuracy'] = train_metrics['accuracy'] - val_metrics['accuracy']
        records.append(row)
    return records

def train_models(x, y):
    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=SEED).split(x, y))
    records = []
    final_models = {}
    grid_records = []
    all_models = MODELS.copy()
    all_models['Majority baseline'] = BASELINE
    for name, (estimator, specs) in all_models.items():
        records.extend(nested_scores(name, estimator, specs, x, y, folds))
        if specs:
            s = tune(estimator, specs, x, y, SEED)
            final_models[name] = s.best_estimator_
            r = pd.DataFrame(s.cv_results_)
            r['model'] = name
            r['selected'] = r.index == s.best_index_
            grid_records.append(r[['model',
                'params',
                'selected',
                'mean_train_f1',
                'mean_test_f1',
                'std_test_f1',
                'mean_train_accuracy',
                'mean_test_accuracy',
                'mean_test_auc']])
        else:
            final_models[name] = pipeline(estimator).fit(x, y)
    cv = pd.DataFrame(records)
    cv.to_csv(OUT / 'nested_cv_folds.csv', index=False)
    grids = pd.concat(grid_records)
    grids.to_csv(OUT / 'hyperparameter_search.csv', index=False)
    summary = cv.groupby('model').agg(train_f1=('train_f1', 'mean'),
        cv_f1=('val_f1', 'mean'),
        cv_f1_sd=('val_f1', 'std'),
        gap_f1=('gap_f1', 'mean'),
        train_accuracy=('train_accuracy', 'mean'),
        cv_accuracy=('val_accuracy', 'mean'),
        gap_accuracy=('gap_accuracy', 'mean'),
        cv_auc=('val_auc', 'mean'),
        cv_recall=('val_recall', 'mean'),
        cv_precision=('val_precision', 'mean'),
        max_fold_f1_gap=('gap_f1', 'max'),
        max_fold_accuracy_gap=('gap_accuracy', 'max'))
    summary.to_csv(OUT / 'nested_cv_summary.csv')
    eligible = summary.loc[list(MODELS)]
    guard = eligible[(eligible.gap_f1 <= GAP_LIMIT) & (eligible.gap_accuracy <= GAP_LIMIT)]
    if guard.empty:
        selected = eligible.cv_f1.idxmax()
    else:
        selected = guard.cv_f1.idxmax()
    (OUT / 'selection.json').write_text(json.dumps(dict(selected_model=selected, gap_guard_met=not guard.empty, gap_limit=GAP_LIMIT, rule='Highest outer CV F1 with both mean gaps <= .05; if none, highest F1 with risk flagged. No holdout used.'), indent=2))
    print('NESTED CV (DEVELOPMENT ONLY)\n', summary.round(3).to_string())
    print('Selected before holdout:', selected, flush=True)
    return (final_models, summary, grids, selected)
