from config import NUM, CAT
from data_exploration import load_data, audit_data, explore
from preprocessing import split_data, export_clean, export_transformed
from models import MODELS, train_models
from evaluation import plot_generalisation, evaluate_holdout

def main():
    data = load_data()
    dev, test = split_data(data)
    x, y = (dev[NUM + CAT], dev.target)
    xt, yt = (test[NUM + CAT], test.target)
    audit_data(data, dev, test)
    export_clean(dev, test)
    explore(dev)
    final_models, summary, grids, selected = train_models(x, y)
    chosen = final_models[selected]
    plot_generalisation(summary, selected, chosen, x, y, MODELS)
    hold, imp = evaluate_holdout(final_models, selected, x, xt, yt, MODELS)
    export_transformed(chosen, x, y, xt, yt)
    print('\nFINAL HYPERPARAMETERS\n', grids.loc[grids.selected, ['model', 'params', 'mean_train_f1', 'mean_test_f1']].to_string(index=False))
    print('\nHOLDOUT\n', hold.round(3).to_string())
    print('\nFEATURE IMPORTANCE\n', imp.round(3).to_string(index=False))
if __name__ == '__main__':
    main()
