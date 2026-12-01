import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay, matthews_corrcoef
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from config import OUT, SEED, save

def score(model, x, y):
    predictions = model.predict(x)
    if hasattr(model, 'decision_function'):
        raw = model.decision_function(x)
    else:
        raw = model.predict_proba(x)[:, 1]
    matrix = confusion_matrix(y, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    metrics = {}
    metrics['accuracy'] = accuracy_score(y, predictions)
    metrics['precision'] = precision_score(y, predictions, zero_division=0)
    metrics['recall'] = recall_score(y, predictions, zero_division=0)
    metrics['f1'] = f1_score(y, predictions, zero_division=0)
    metrics['auc'] = roc_auc_score(y, raw)
    metrics['specificity'] = tn / (tn + fp)
    metrics['mcc'] = matthews_corrcoef(y, predictions)
    metrics['tn'] = int(tn)
    metrics['fp'] = int(fp)
    metrics['fn'] = int(fn)
    metrics['tp'] = int(tp)
    return (metrics, raw)

def plot_generalisation(summary, selected, chosen, x, y, model_names):
    z = summary.loc[list(model_names)]
    fig, ax = plt.subplots(figsize=(8, 4))
    i = np.arange(len(z))
    ax.bar(i - 0.18, z.train_f1, 0.36, label='Training')
    ax.bar(i + 0.18, z.cv_f1, 0.36, yerr=z.cv_f1_sd, label='Validation (SD)', capsize=4)
    ax.set_xticks(i, z.index)
    ax.set_ylim(0, 1.06)
    ax.set_ylabel('F1')
    ax.legend(loc='lower right')
    ax.set_title('Nested CV: training versus validation')
    save('cv_gap.png')
    sizes, tr, va = learning_curve(clone(chosen),
        x,
        y,
        train_sizes=[0.35, 0.5, 0.7, 1.0],
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        scoring='f1',
        shuffle=True,
        random_state=SEED,
        n_jobs=1)
    pd.DataFrame(dict(train_size=sizes, train_f1=tr.mean(1), validation_f1=va.mean(1), validation_sd=va.std(1))).to_csv(OUT / 'learning_curve.csv', index=False)
    plt.figure(figsize=(7, 4))
    plt.plot(sizes, tr.mean(1), 'o-', label='Training')
    plt.plot(sizes, va.mean(1), 'o-', label='Validation')
    plt.fill_between(sizes, va.mean(1) - va.std(1), va.mean(1) + va.std(1), alpha=0.15)
    plt.xlabel('Training examples')
    plt.ylabel('F1')
    plt.ylim(0, 1.05)
    plt.legend()
    plt.title('Learning curve: ' + selected + ' (development only)')
    save('learning_curve.png')

def evaluate_holdout(final_models, selected, x, xt, yt, model_names):
    chosen = final_models[selected]
    results = []
    predictions = pd.DataFrame(dict(source_row=xt.index, target=yt.to_numpy()))
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, model in final_models.items():
        m, raw = score(model, xt, yt)
        row = {'model': name}
        row.update(m)
        results.append(row)
        predictions[name + '_prediction'] = model.predict(xt)
        predictions[name + '_score'] = raw
        fpr, tpr, _ = roc_curve(yt, raw)
        ax.plot(fpr, tpr, label=f"{name} ({m['auc']:.3f})")
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    ax.set_xlabel('False positive rate')
    ax.set_ylabel('True positive rate')
    ax.legend(loc='lower right', fontsize=8)
    ax.set_title('Locked holdout ROC curves')
    save('roc.png')
    hold = pd.DataFrame(results).set_index('model')
    hold.to_csv(OUT / 'holdout_metrics.csv')
    predictions.to_csv(OUT / 'holdout_predictions.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.5))
    for ax, name in zip(axes, model_names):
        ConfusionMatrixDisplay.from_predictions(yt,
            final_models[name].predict(xt),
            display_labels=['Absent', 'Present'],
            ax=ax,
            colorbar=False)
        ax.set_title(name, fontsize=10)
    save('confusion.png')
    pi = permutation_importance(chosen, xt, yt, scoring='roc_auc', n_repeats=30, random_state=SEED, n_jobs=1)
    imp = pd.DataFrame(dict(feature=x.columns, mean_auc_decrease=pi.importances_mean, sd=pi.importances_std)).sort_values('mean_auc_decrease', ascending=False)
    imp.to_csv(OUT / 'permutation_importance.csv', index=False)
    a = imp.iloc[::-1]
    plt.figure(figsize=(7, 5))
    plt.barh(a.feature, a.mean_auc_decrease, xerr=a.sd)
    plt.axvline(0, color='black', linewidth=0.8)
    plt.xlabel('Mean holdout AUC decrease (SD across shuffles)')
    plt.title('Permutation importance: ' + selected)
    save('importance.png')
    return (hold, imp)
