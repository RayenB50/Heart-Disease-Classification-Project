import sys

from config import NUM, CAT, OUT, FIG, PROC
from data_exploration import load_data, audit_data, explore
from preprocessing import split_data, export_clean, export_transformed
from models import MODELS, train_models
from evaluation import plot_generalisation, evaluate_holdout, plot_knn_neighbours, plot_fitted_tree, plot_svm_boundary


def model_menu(final_models, summary, grids, hold, selected, xt, yt):
    names = list(MODELS)
    while True:
        print('\nMODEL DEMONSTRATION')
        print('1. KNN')
        print('2. Decision tree')
        print('3. Linear SVM')
        print('4. Compare all classifiers')
        print('0. Exit')
        try:
            choice = input('Choose an option: ').strip()
        except EOFError:
            break
        if choice == '0':
            break
        if choice == '4':
            print(hold.round(3).to_string())
            print('Model selected before holdout:', selected)
            continue
        if choice not in ['1', '2', '3']:
            print('Please enter 0, 1, 2, 3 or 4.')
            continue
        name = names[int(choice) - 1]
        print('\nMODEL:', name)
        columns = ['params', 'mean_train_f1', 'mean_test_f1']
        rows = grids.loc[(grids.model == name) & grids.selected, columns]
        print(rows.to_string(index=False))
        print('\nCross-validation:')
        print(summary.loc[name].round(3).to_string())
        print('\nIndependent test results:')
        print(hold.loc[name].round(3).to_string())
        print('\nChoose an existing held-out record to demonstrate a prediction.')
        print('Record numbers: 1 to', len(xt))
        try:
            record = input('Record number (Enter to return): ').strip()
        except EOFError:
            break
        if record == '':
            continue
        if not record.isdecimal():
            print('Invalid record number.')
            continue
        number = int(record)
        if number < 1 or number > len(xt):
            print('Invalid record number.')
            continue
        row = xt.iloc[[number - 1]]
        actual = int(yt.iloc[number - 1])
        prediction = int(final_models[name].predict(row)[0])
        print('\nDataset source row:', row.index[0])
        print(row.to_string(index=False))
        print('Actual diagnosis:', actual)
        print('Predicted diagnosis:', prediction)
        print('Labels: 0 = absent, 1 = present')
        print('Educational demonstration only; not a clinical diagnosis.')


def main():
    print('HEART DISEASE CLASSIFICATION')
    data = load_data()
    dev, test = split_data(data)
    x = dev[NUM + CAT]
    y = dev.target
    xt = test[NUM + CAT]
    yt = test.target
    print('\n1. DATASET AUDIT')
    print('Patients:', len(data))
    print('Original predictors:', 13)
    print('Retained predictors:', len(NUM + CAT))
    print('Class counts:')
    print(data.target.value_counts().sort_index().to_string())
    print('Missing values:')
    missing = data.isna().sum()
    print(missing[missing > 0].to_string())
    audit_data(data, dev, test)
    explore(dev)
    print('\nDevelopment numerical statistics:')
    print(dev[NUM].describe().round(2).to_string())
    print('\n2. DATA PREPROCESSING')
    print('Development patients:', len(dev))
    print('Test patients:', len(test))
    print('Excluded predictor: ca')
    print('Numerical: median imputation and standardisation')
    print('Categorical: mode imputation and one-hot encoding')
    print('Transformations are fitted within training folds.')
    export_clean(dev, test)
    print('\n3. MODEL TRAINING AND VALIDATION', flush=True)
    final_models, summary, grids, selected = train_models(x, y)
    chosen = final_models[selected]
    plot_generalisation(summary, MODELS)
    print('\nFINAL HYPERPARAMETERS')
    columns = ['model', 'params', 'mean_train_f1', 'mean_test_f1']
    selected_rows = grids.loc[grids.selected, columns]
    print(selected_rows.to_string(index=False))
    print('\n4. INDEPENDENT TEST EVALUATION')
    hold = evaluate_holdout(final_models, xt, yt, MODELS)
    plot_knn_neighbours(final_models['KNN'], x, y, xt.iloc[[4]])
    plot_fitted_tree(final_models['Decision tree'])
    plot_svm_boundary(final_models['Linear SVM'], x, y)
    export_transformed(chosen, x, y, xt, yt)
    print('\nHOLDOUT')
    print(hold.round(3).to_string())
    print('\nSelected model:', selected)
    print('Processed datasets:', PROC)
    print('Result tables:', OUT)
    print('Figures:', FIG)
    if '--no-menu' not in sys.argv:
        model_menu(final_models, summary, grids, hold, selected, xt, yt)


if __name__ == '__main__':
    main()
