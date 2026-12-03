import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay, matthews_corrcoef
from sklearn.tree import plot_tree
from config import OUT, save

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

def plot_generalisation(summary, model_names):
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

def evaluate_holdout(final_models, xt, yt, model_names):
    results = []
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, model in final_models.items():
        m, raw = score(model, xt, yt)
        row = {'model': name}
        row.update(m)
        results.append(row)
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
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.5))
    for ax, name in zip(axes, model_names):
        ConfusionMatrixDisplay.from_predictions(yt,
            final_models[name].predict(xt),
            display_labels=['Absent', 'Present'],
            ax=ax,
            colorbar=False)
        ax.set_title(name, fontsize=10)
    save('confusion.png')
    return hold



def plot_knn_neighbours(fitted, x, y, record):
    prep = fitted.named_steps['prep']
    knn = fitted.named_steps['model']
    query = prep.transform(record)
    indices = knn.kneighbors(query, return_distance=False)[0]
    labels = y.iloc[indices]
    prediction = fitted.predict(record)[0]
    absent = int((labels == 0).sum())
    present = int((labels == 1).sum())
    categories = {3: 0, 6: 1, 7: 2}
    imputer = prep.named_transformers_['cat'].named_steps['impute']
    mode = imputer.statistics_[list(imputer.feature_names_in_).index('thal')]
    positions = x.thal.fillna(mode).map(categories)
    random = np.random.RandomState(42)
    positions = positions + random.uniform(-0.17, 0.17, len(x))
    record_position = record.thal.fillna(mode).map(categories)
    fig, ax = plt.subplots(figsize=(10, 6))
    for label, name, color in [(0, 'Absent', 'tab:blue'), (1, 'Present', 'tab:orange')]:
        mask = y == label
        ax.scatter(x.loc[mask, 'thalach'], positions[mask],
                   color=color, alpha=0.65, label=name)
    ax.scatter(x.iloc[indices].thalach, positions.iloc[indices], s=90,
               facecolors='none', edgecolors='black', linewidths=1.2,
               label=f'{len(indices)} actual neighbours')
    ax.scatter(record.thalach, record_position, marker='*', s=240,
               color='tab:green', edgecolors='black', zorder=5, label='Holdout record 5')
    ax.set_xlabel('Maximum heart rate (bpm)')
    ax.set_ylabel('Thallium test result (display jitter only)')
    ax.set_yticks([0, 1, 2], ['Normal (3)', 'Fixed defect (6)', 'Reversible defect (7)'])
    ax.set_ylim(-0.48, 2.48)
    ax.grid(axis='y', alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_title(f'KNN: {absent} absent, {present} present | prediction = {prediction}\n'
                 'Neighbours selected using all transformed features', fontsize=12)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=9)
    save('knn_classification.png')



def plot_fitted_tree(fitted):
    prep = fitted.named_steps['prep']
    tree = fitted.named_steps['model']
    names = prep.get_feature_names_out()
    plt.figure(figsize=(9, 5))
    plot_tree(tree, feature_names=names, class_names=['Absent', 'Present'],
              filled=True, rounded=True, proportion=False, fontsize=11)
    plt.title('Fitted decision tree (242 development records)')
    save('decision_tree.png')



def plot_svm_boundary(fitted, x, y):
    reference = {}
    for col in x.columns:
        if col in ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']:
            reference[col] = x[col].median()
        else:
            reference[col] = x[col].mode().iloc[0]
    heart = np.linspace(x.thalach.min() - 5, x.thalach.max() + 5, 120)
    depression = np.linspace(0, x.oldpeak.max() + 0.3, 120)
    xx, yy = np.meshgrid(heart, depression)
    grid = pd.DataFrame([reference] * xx.size, columns=x.columns)
    grid['thalach'] = xx.ravel()
    grid['oldpeak'] = yy.ravel()
    scores = fitted.decision_function(grid).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.contourf(xx, yy, scores, levels=[-np.inf, 0, np.inf],
                colors=['tab:blue', 'tab:orange'], alpha=0.12)
    ax.contour(xx, yy, scores, levels=[0], colors='black')
    ax.contour(xx, yy, scores, levels=[-1, 1], colors='gray', linestyles='--')
    ax.plot([], [], color='black', label='Decision boundary (0)')
    ax.plot([], [], color='gray', linestyle='--', label='Margins (-1, +1)')
    for label, name, color in [(0, 'Actual absent', 'tab:blue'), (1, 'Actual present', 'tab:orange')]:
        part = x[y == label]
        ax.scatter(part.thalach, part.oldpeak, color=color, alpha=0.55, label=name)
    ax.set_xlabel('Maximum heart rate (bpm)')
    ax.set_ylabel('ST depression (oldpeak)')
    ax.set_title('Fitted Linear SVM: two-feature decision slice')
    ax.legend(loc='upper right', fontsize=8)
    fig.text(0.5, 0.015, 'Other predictors fixed at development medians/modes; points show actual labels.',
             ha='center', fontsize=8)
    fig.subplots_adjust(bottom=0.13)
    save('svm_classification.png')
