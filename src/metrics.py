import numpy as np


def confusion_matrix(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return np.array([[tn, fp], [fn, tp]])


def precision_recall_f1(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def classification_scores(y_true, y_pred):
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred)
    precision, recall, f1_spam = precision_recall_f1(tp, fp, fn)
    _, _, f1_ham = precision_recall_f1(tn, fn, fp)
    return {
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "spam_precision": precision, "spam_recall": recall, "spam_f1": f1_spam,
        "ham_f1": f1_ham, "macro_f1": (f1_spam + f1_ham) / 2,
    }


def bootstrap_indices(n, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def bootstrap_macro_f1(y_true, y_pred, n_boot=1000, seed=42):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    samples = bootstrap_indices(len(y_true), n_boot, seed)
    return np.array([classification_scores(y_true[i], y_pred[i])["macro_f1"] for i in samples])
