import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd

from .data import DEFAULT_DATA, load_data, stratified_split
from .decomposition import fisher_ratio
from .logistic import LogisticRegressionGD
from .metrics import bootstrap_macro_f1, classification_scores, confusion_matrix
from .pipeline import (K_VALUES, MAX_FEATURES, METHODS, MIN_DF, SAVED_METHODS, SEED,
                       SHRINKAGE_VALUES, TOLERANCE, SpamPipeline, save_pipeline, to_binary)
from .plots import make_plots
from .predict import predict_message

N_BOOT = 1000
DEMO_MESSAGES = [
    "Can we meet at the library tomorrow?",
    "Congratulations! You have won a free prize. Call now to claim your cash reward!",
]
TFIDF_VARIANTS = [
    ("log", "smooth"), ("raw", "smooth"), ("binary", "smooth"), ("length", "smooth"),
    ("augmented", "smooth"), ("log", "plain"), ("log", "prob"), ("log", "none"),
]


def save_json(path, values):
    Path(path).write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare_data(data_path, results):
    frame, summary = load_data(data_path)
    splits = stratified_split(frame, (0.7, 0.15, 0.15), seed=SEED)
    summary["splits"] = {
        name: {"rows": len(part), "ham": int((part["label"] == "ham").sum()),
               "spam": int((part["label"] == "spam").sum())}
        for name, part in splits.items()
    }
    save_json(results / "data_summary.json", summary)
    return splits


def fit_and_score(model, train, evaluation):
    start = time.perf_counter()
    model.fit(train["text"].tolist(), train["label"])
    seconds = time.perf_counter() - start
    texts, y_true = evaluation["text"].tolist(), to_binary(evaluation["label"])
    y_pred = model.predict(texts)
    reducer = model.reducer
    decomposed = model.method in ("svd", "pca")
    row = {"method": model.method, "k": model.k, "shrinkage": model.shrinkage,
           "dimensions": MAX_FEATURES if reducer is None else reducer.k,
           **classification_scores(y_true, y_pred)}
    row["reconstruction_loss"] = reducer.loss() if decomposed else None
    row["retained_ratio"] = reducer.score() if decomposed else None
    row["fisher_ratio_fit"] = reducer.score() if model.method == "lda" else None
    row["fisher_ratio_eval"] = (fisher_ratio(model.features(texts), y_true)
                                if model.method == "lda" else None)
    row["decomposition_iterations"] = reducer.n_iter_ if decomposed else None
    row["gd_epochs"] = model.classifier.n_epochs_
    row["final_train_loss"] = model.classifier.loss_history_[-1]
    row["fit_seconds"] = seconds
    return model, row, y_pred


def as_table(rows):
    table = pd.DataFrame(rows)
    for column in ("k", "decomposition_iterations"):
        table[column] = table[column].astype("Int64")
    return table


def add_bootstrap(table, predictions, y_true):
    samples = [bootstrap_macro_f1(y_true, y_pred, N_BOOT, SEED) for y_pred in predictions]
    table["macro_f1_std"] = [s.std(ddof=1) for s in samples]
    table["macro_f1_low"] = [np.percentile(s, 2.5) for s in samples]
    table["macro_f1_high"] = [np.percentile(s, 97.5) for s in samples]
    return table


def paired_difference(y_true, y_pred, y_reference):
    difference = (bootstrap_macro_f1(y_true, y_pred, N_BOOT, SEED)
                  - bootstrap_macro_f1(y_true, y_reference, N_BOOT, SEED))
    return {"diff_mean": difference.mean(), "diff_low": np.percentile(difference, 2.5),
            "diff_high": np.percentile(difference, 97.5), "share_better": np.mean(difference > 0)}


def run_validation_sweep(splits):
    configs = [("baseline", None)] + [(m, k) for m in ("svd", "pca") for k in K_VALUES]
    rows, predictions, spectrum = [], [], {}
    for method, k in configs:
        model, row, y_pred = fit_and_score(SpamPipeline(method, k), splits["train"],
                                           splits["validation"])
        rows.append(row)
        predictions.append(y_pred)
        print(f"Validation {method:8s} k={k}: macro-F1={row['macro_f1']:.4f}, "
              f"{row['fit_seconds']:.1f} giây")
        if k == max(K_VALUES):
            spectrum[method] = {"singular_values": model.reducer.singular_values_.tolist(),
                                "total_energy": model.reducer.total_energy_}
    y_val = to_binary(splits["validation"]["label"])
    return add_bootstrap(as_table(rows), predictions, y_val), spectrum, predictions


def run_lda_sweep(splits):
    rows, predictions = [], []
    for shrinkage in SHRINKAGE_VALUES:
        model, row, y_pred = fit_and_score(SpamPipeline("lda", shrinkage=shrinkage),
                                           splits["train"], splits["validation"])
        rows.append(row)
        predictions.append(y_pred)
        print(f"Validation lda      ε={shrinkage}: macro-F1={row['macro_f1']:.4f}")
    y_val = to_binary(splits["validation"]["label"])
    return add_bootstrap(as_table(rows), predictions, y_val), predictions


def run_tfidf_variants(splits, method="baseline", k=None):
    rows, predictions = [], []
    for tf, idf in TFIDF_VARIANTS:
        _, row, y_pred = fit_and_score(SpamPipeline(method, k, tf=tf, idf=idf),
                                       splits["train"], splits["validation"])
        rows.append({"tf": tf, "idf": idf, **row})
        predictions.append(y_pred)
        print(f"TF-IDF tf={tf:9s} idf={idf:6s} {method} k={k}: macro-F1={row['macro_f1']:.4f}")
    y_val = to_binary(splits["validation"]["label"])
    table = add_bootstrap(as_table(rows), predictions, y_val)
    differences = [paired_difference(y_val, y_pred, predictions[0]) for y_pred in predictions]
    return pd.concat([table, pd.DataFrame(differences)], axis=1)


def choose_k(validation, method, tolerance=TOLERANCE):
    rows = validation.loc[validation["method"] == method]
    close = rows.loc[rows["macro_f1"].max() - rows["macro_f1"] <= tolerance]
    return int(close["k"].min())


def choose_shrinkage(validation, tolerance=TOLERANCE):
    rows = validation.loc[validation["method"] == "lda"]
    close = rows.loc[rows["macro_f1"].max() - rows["macro_f1"] <= tolerance]
    return float(close["shrinkage"].max())


def choose_all(validation):
    return {"svd": choose_k(validation, "svd"), "pca": choose_k(validation, "pca"),
            "lda_shrinkage": choose_shrinkage(validation)}


def final_model(method, selected):
    if method == "lda":
        return SpamPipeline("lda", shrinkage=selected["lda_shrinkage"])
    return SpamPipeline(method, selected.get(method))


def refit_and_test(splits, selected, output_root):
    development = pd.concat([splits["train"], splits["validation"]])
    test_texts, y_test = splits["test"]["text"].tolist(), to_binary(splits["test"]["label"])
    rows, predictions, matrices, loss_history, demos = [], [], {}, {}, []
    for method in METHODS:
        model, row, y_pred = fit_and_score(final_model(method, selected), development, splits["test"])
        rows.append(row)
        predictions.append(y_pred)
        matrices[method] = confusion_matrix(y_test, y_pred).tolist()
        loss_history[method] = [round(float(j), 10) for j in model.classifier.loss_history_]
        if method in SAVED_METHODS:
            save_pipeline(model, output_root / "models" / method)
        demos += [{"method": method, **predict_message(model, text)} for text in DEMO_MESSAGES]
        print(f"TEST {method:8s}: accuracy={row['accuracy']:.4f}, macro-F1={row['macro_f1']:.4f}")
    results = output_root / "results"
    test = add_bootstrap(as_table(rows), predictions, y_test)
    test.to_csv(results / "test_metrics.csv", index=False)
    save_json(results / "confusion_matrices.json", {"labels": ["ham", "spam"], "matrices": matrices})
    save_json(results / "loss_history.json", loss_history)
    save_json(results / "demo_predictions.json", demos)
    return test


def save_run_config(results):
    classifier = LogisticRegressionGD()
    save_json(results / "run_config.json", {
        "seed": SEED, "split": [0.7, 0.15, 0.15],
        "tfidf": {"max_features": MAX_FEATURES, "min_df": MIN_DF, "token_pattern": r"\b\w\w+\b",
                  "tf": "1 + log f", "idf": "log((1+N)/(1+df)) + 1", "norm": "l2",
                  "variants_checked": [f"tf={tf}, idf={idf}" for tf, idf in TFIDF_VARIANTS]},
        "decomposition": {"k_values": list(K_VALUES), "method": "orthogonal iteration",
                          "tol": 1e-8, "max_iter": 5000, "fit": "fit riêng từng k"},
        "lda": {"shrinkage_values": list(SHRINKAGE_VALUES),
                "direction": "(S_W + shrinkage*I)^-1 (mu_spam - mu_ham)",
                "scale": "trung bình z^2 trên tập fit bằng 1"},
        "logistic_regression": {"lambda": classifier.lam, "learning_rate": classifier.lr,
                                "max_epochs": classifier.epochs, "tol": classifier.tol,
                                "threshold": 0.5},
        "selection": {
            "k": f"macro-F1 validation cao nhất; các k kém cao nhất không quá {TOLERANCE} "
                 "thì lấy k nhỏ nhất",
            "lda_shrinkage": f"macro-F1 validation cao nhất; các giá trị kém cao nhất không quá "
                             f"{TOLERANCE} thì lấy shrinkage lớn nhất",
            "tolerance": TOLERANCE,
        },
        "bootstrap": {"n_boot": N_BOOT, "seed": SEED, "interval": "percentile 2.5-97.5"},
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
    })


def run(data_path=DEFAULT_DATA, output_root=Path("outputs")):
    output_root = Path(output_root)
    results = output_root / "results"
    for folder in ("results", "figures", "models"):
        (output_root / folder).mkdir(parents=True, exist_ok=True)
    splits = prepare_data(data_path, results)
    validation, spectrum, _ = run_validation_sweep(splits)
    lda_validation, _ = run_lda_sweep(splits)
    validation = pd.concat([validation, lda_validation], ignore_index=True)
    validation.to_csv(results / "validation_metrics.csv", index=False)
    save_json(results / "spectrum.json", spectrum)
    selected = choose_all(validation)
    save_json(results / "selected_k.json", selected)
    print("Tham số chọn trên validation:", selected)
    refit_and_test(splits, selected, output_root)
    save_run_config(results)
    make_plots(output_root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chọn k trên validation, fit lại rồi đánh giá test một lần.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    run(args.data, args.output_root)
