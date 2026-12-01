from config import NUM, CAT, OUT, FIG, PROC
from data_exploration import load_data, audit_data, explore
from preprocessing import split_data, export_clean, export_transformed
from models import MODELS, train_models
from evaluation import plot_generalisation, evaluate_holdout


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
    plot_generalisation(summary, selected, chosen, x, y, MODELS)
    print('\nFINAL HYPERPARAMETERS')
    columns = ['model', 'params', 'mean_train_f1', 'mean_test_f1']
    selected_rows = grids.loc[grids.selected, columns]
    print(selected_rows.to_string(index=False))
    print('\n4. INDEPENDENT TEST EVALUATION')
    hold, imp = evaluate_holdout(final_models, selected, x, xt, yt, MODELS)
    export_transformed(chosen, x, y, xt, yt)
    print('\nHOLDOUT')
    print(hold.round(3).to_string())
    print('\nFEATURE IMPORTANCE')
    print(imp.round(3).to_string(index=False))
    print('\nSelected model:', selected)
    print('Processed datasets:', PROC)
    print('Result tables:', OUT)
    print('Figures:', FIG)


if __name__ == '__main__':
    main()
