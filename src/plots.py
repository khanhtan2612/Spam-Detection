import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"baseline": "#555555", "svd": "#257de0", "pca": "#f47230", "lda": "#00b894"}
NAMES = {"baseline": "Không giảm chiều (TF-IDF)", "svd": "SVD", "pca": "PCA", "lda": "LDA"}
STYLES = {"baseline": "-", "svd": "-", "pca": "--", "lda": ":"}
MARKERS = {"svd": "o", "pca": "s"}


def _save(fig, path):
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _style(ax):
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def plot_class_distribution(class_counts, path):
    fig, ax = plt.subplots(figsize=(5, 3.2), layout="constrained")
    labels = ["ham", "spam"]
    bars = ax.bar(labels, [class_counts[c] for c in labels], color="#8a8a8a", width=0.6)
    ax.bar_label(bars)
    ax.set(title="Số tin nhắn mỗi lớp sau làm sạch", ylabel="Số tin nhắn")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, path)


def plot_retention(spectrum, path, k_values=(10, 20, 50, 100, 150, 200, 300, 400, 500)):
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    for method in ("svd", "pca"):
        sigma = np.asarray(spectrum[method]["singular_values"])
        score = np.cumsum(sigma ** 2) / spectrum[method]["total_energy"]
        k = np.arange(1, len(sigma) + 1)
        marks = [k_value - 1 for k_value in k_values if k_value <= len(sigma)]
        ax.plot(k, score, color=COLORS[method], linestyle=STYLES[method], linewidth=2,
                label=NAMES[method])
        ax.scatter(k[marks], score[marks], color=COLORS[method], marker=MARKERS[method],
                   s=30, zorder=3, edgecolor="white", linewidth=1)
    ax.set(xlabel="Số chiều k", ylabel="Score = tỷ lệ giữ lại", ylim=(0, 1), xlim=(0, len(sigma) + 10),
           title="Score của SVD/PCA trên train (loss = phần còn lại)")
    ax.legend(loc="lower right")
    _style(ax)
    _save(fig, path)


def plot_learning_rates(histories, path):
    fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
    for color, (lr, history) in zip(("#257de0", "#f47230", "#00b894"), histories.items()):
        ax.plot(history, color=color, linewidth=2, label=f"η = {lr}")
    ax.set(xlabel="Epoch", ylabel="Loss J(w, b)", yscale="log", title="Chọn learning rate η")
    ax.legend()
    _style(ax)
    _save(fig, path)


def plot_loss_curves(loss_history, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    for method, history in loss_history.items():
        ax.plot(history, color=COLORS[method], linestyle=STYLES[method], linewidth=2,
                label=f"{NAMES[method]} ({len(history) - 1} epoch)")
    ax.set(xlabel="Epoch", ylabel="Loss J(w, b)", yscale="log",
           title="Gradient descent: loss giảm dần rồi hội tụ")
    ax.legend()
    _style(ax)
    _save(fig, path)


def plot_validation_f1(validation, selected, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    baseline = validation.loc[validation["method"] == "baseline"].iloc[0]
    for ax, column, title in zip(axes, ("macro_f1", "spam_recall"),
                                 ("Macro-F1 (thanh dọc: khoảng bootstrap 95%)", "Recall lớp spam")):
        for shift, method in zip((0.96, 1.04), ("svd", "pca")):
            rows = validation.loc[validation["method"] == method].sort_values("k")
            k = rows["k"].to_numpy(dtype=float)
            if column == "macro_f1":
                ax.errorbar(k * shift, rows[column],
                            yerr=[rows[column] - rows["macro_f1_low"], rows["macro_f1_high"] - rows[column]],
                            color=COLORS[method], linewidth=0, elinewidth=1, alpha=0.45)
            ax.plot(k * shift, rows[column], color=COLORS[method], linestyle=STYLES[method],
                    marker=MARKERS[method], markersize=6, linewidth=2, label=NAMES[method])
            chosen = rows.loc[rows["k"] == selected[method]]
            ax.scatter(chosen["k"].to_numpy(dtype=float) * shift, chosen[column], s=160,
                       facecolor="none", edgecolor=COLORS[method], linewidth=2, zorder=4)
        ax.axhline(baseline[column], color=COLORS["baseline"], linestyle="--", linewidth=1.5,
                   label=f"{NAMES['baseline']}, 1000 chiều")
        ks = sorted(validation.loc[validation["method"] == "svd", "k"].astype(int))
        ax.set_xscale("log")
        ax.set_xticks(ks, labels=[str(k) for k in ks])
        ax.minorticks_off()
        ax.set(xlabel="Số chiều k (trục log)", title=title)
        _style(ax)
    axes[0].set_ylabel("Giá trị trên validation")
    axes[1].legend(loc="lower right")
    fig.suptitle("Chọn k trên validation (vòng tròn rỗng: k được chọn)")
    _save(fig, path)


def plot_confusion_matrices(matrices, path):
    fig = plt.figure(figsize=(3.2 * len(matrices), 3.2), layout="constrained")
    for index, (method, matrix) in enumerate(matrices.items(), start=1):
        matrix = np.asarray(matrix)
        plt.subplot(1, len(matrices), index)
        plt.imshow(matrix, cmap="Blues")
        for i in range(2):
            for j in range(2):
                color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
                plt.text(j, i, matrix[i, j], ha="center", va="center", color=color, fontsize=13)
        plt.xticks([0, 1], ["ham", "spam"])
        plt.yticks([0, 1], ["ham", "spam"])
        plt.xlabel("Dự đoán")
        plt.ylabel("Thực tế")
        plt.title(NAMES[method] if method != "baseline" else "Không giảm chiều")
    _save(fig, path)


def make_plots(root=Path("outputs")):
    root = Path(root)
    results, figures = root / "results", root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    read = lambda name: json.loads((results / name).read_text(encoding="utf-8"))
    validation = pd.read_csv(results / "validation_metrics.csv")
    plot_class_distribution(read("data_summary.json")["class_counts"], figures / "class_distribution.png")
    plot_retention(read("spectrum.json"), figures / "retention.png",
                   sorted(validation.loc[validation["method"] == "svd", "k"].astype(int)))
    plot_validation_f1(validation, read("selected_k.json"), figures / "validation_f1.png")
    plot_loss_curves(read("loss_history.json"), figures / "loss_curve.png")
    plot_confusion_matrices(read("confusion_matrices.json")["matrices"], figures / "test_confusion.png")


if __name__ == "__main__":
    make_plots()
