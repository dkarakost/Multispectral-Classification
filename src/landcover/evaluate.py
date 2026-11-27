import numpy as np
import pandas as pd 
from sklearn.metrics import jaccard_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.base import clone
from sklearn.model_selection import train_test_split, StratifiedKFold
from landcover.visualization import COLOR_MAP



ClASS_IDS = list(range(10))
CLASS_NAMES = [name for _, name in COLOR_MAP.values()]


def macro_iou(y_true, y_pred):
    return jaccard_score(y_true, y_pred, average="macro")


def per_class_iou(y_true, y_pred, class_ids):
    """IoU for each class. Returns a dict {class_id: iou}."""
    scores = jaccard_score(y_true, y_pred, labels=class_ids, average=None, zero_division=0)
    return dict(zip(class_ids, scores))


def normalized_confusion(y_true, y_pred, class_ids):
    """Confusion matrix where each row sums to 1 (share of each true class)."""
    cm = confusion_matrix(y_true, y_pred, labels=class_ids)
    return cm / cm.sum(axis=1, keepdims=True)


def class_balance(y):
    """Table with the number and share of pixels per class."""
    counts = np.bincount(y, minlength=10)
    return pd.DataFrame({
        "class": CLASS_NAMES,
        "pixels": counts,
        "share_%": (100 * counts / counts.sum()).round(2),
    })

def evaluate_region(model, X_train,y_train,X_val,y_val):
        """Train on Arnhem, test on Renkum."""
        model = clone(model)
        model.fit(X_train,y_train)
        pred = model.predict(X_val)
        print("Macro IoU:", round(macro_iou(y_val, pred), 4))
        return y_val, pred 



def evaluation_split(model,X,y,test_size = 0.3): 
    """Random split, e.g. test_size=0.3 gives 70/30."""
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    return evaluate_region(model, X_train, y_train, X_val, y_val)

def evaluate_kfold(model, X, y, n_splits=5):
    scores = []
    kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    for train_idx, val_idx in kfold.split(X, y):
        m = clone(model)

        m.fit(X[train_idx], y[train_idx])
        pred = m.predict(X[val_idx])

        score = macro_iou(y[val_idx], pred)
        scores.append(score)

        print("Fold score:", round(score, 4))

    print(f"Macro IoU: {np.mean(scores):.4f} ± {np.std(scores):.4f}")

    return scores