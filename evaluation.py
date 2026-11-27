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
