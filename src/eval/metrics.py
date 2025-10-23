
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

def print_report(y_true, y_prob, threshold=0.5):
    y_true = np.array(y_true).astype(int)
    y_pred = (np.array(y_prob) >= threshold).astype(int)
    print(confusion_matrix(y_true, y_pred))
    print(classification_report(y_true, y_pred, digits=3))
    try:
        print("ROC-AUC:", roc_auc_score(y_true, y_prob))
    except Exception:
        pass
