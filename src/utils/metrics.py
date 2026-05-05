import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

def evaluate_performance(y_true, y_pred):
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    return {
        "accuracy": accuracy_score(y_true_arr, y_pred_arr),
        "f1": f1_score(y_true_arr, y_pred_arr, average='macro', zero_division=0),
        "confusion_matrix": confusion_matrix(y_true_arr, y_pred_arr, labels=["NORMAL", "WARNING", "CRITICAL"])
    }