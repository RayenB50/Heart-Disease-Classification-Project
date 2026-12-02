import json
import pandas as pd
import matplotlib.pyplot as plt
from config import ROOT, OUT, COLS, NUM, CAT, save

def load_data():
    data = pd.read_csv(ROOT / 'data/raw/processed.cleveland.data', names=COLS, na_values=['?', '-9', '-9.0'])
    assert data.shape == (303, 14)
    assert data.num.isin([0, 1, 2, 3, 4]).all()
    assert not data[NUM + CAT].duplicated().any(), 'Duplicate predictors require group-aware splitting.'
    data['target'] = (data.num > 0).astype(int)
    return data

def audit_data(data, dev, test):
    audit = {}
    audit['rows'] = len(data)
    audit['source_class_counts'] = data.num.value_counts().sort_index().to_dict()
    audit['missing'] = data[COLS].isna().sum().to_dict()
    audit['duplicates'] = int(data[COLS].duplicated().sum())
    audit['dev_classes'] = dev.target.value_counts().sort_index().to_dict()
    audit['test_classes'] = test.target.value_counts().sort_index().to_dict()
    audit['development_missing'] = dev[COLS].isna().sum().to_dict()
    (OUT / 'audit.json').write_text(json.dumps(audit, indent=2))

def explore(dev):
    dev[NUM].describe().T.to_csv(OUT / 'summary_statistics.csv')
    q1 = dev[NUM].quantile(0.25)
    q3 = dev[NUM].quantile(0.75)
    iqr = q3 - q1
    ((dev[NUM] < q1 - 1.5 * iqr) | (dev[NUM] > q3 + 1.5 * iqr)).sum().rename('IQR_flags').to_csv(OUT / 'outliers.csv')
    dev[NUM].hist(bins=12, figsize=(9, 6))
    plt.suptitle('Development set: numerical distributions')
    save('distributions.png')
    counts = pd.crosstab(dev.cp, dev.target)
    counts.to_csv(OUT / 'chest_pain_counts.csv')
    counts.div(counts.sum(axis=1), axis=0).plot.bar(stacked=True, figsize=(7, 4), rot=0)
    plt.xlabel('Chest pain type (UCI codes)')
    plt.ylabel('Proportion')
    plt.title('Diagnosis by chest pain type (development)')
    plt.legend(['Absent', 'Present'])
    save('chest_pain.png')
    plt.figure(figsize=(7, 5))
    for label, name, color in [(0, 'Absent', 'tab:blue'), (1, 'Present', 'tab:orange')]:
        part = dev[dev.target == label]
        plt.scatter(part.thalach, part.oldpeak, label=name, color=color, alpha=0.65)
    plt.xlabel('Maximum heart rate (bpm)')
    plt.ylabel('ST depression (oldpeak)')
    plt.title('Development set: heart rate and ST depression')
    plt.legend()
    save('relationships.png')
    dev.groupby('target')[NUM].median().to_csv(OUT / 'class_medians.csv')
    pd.crosstab(dev.sex, dev.target).to_csv(OUT / 'sex_counts.csv')

    correlation = dev[NUM + ['target']].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(correlation, cmap='coolwarm', vmin=-1, vmax=1)
    fig.colorbar(image, ax=ax, label='Pearson correlation')
    labels = correlation.columns
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha='right')
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = correlation.iloc[i, j]
            color = 'black'
            if abs(value) > 0.7:
                color = 'white'
            ax.text(j, i, f'{value:.2f}', ha='center', va='center', color=color)
    ax.set_title('Numerical features and diagnosis (development only)')
    save('correlation.png')
