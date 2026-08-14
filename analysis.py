"""
Analysis script for Emoji Prediction from Text Context.

Generates 13 visualizations with coral + slate + lime palette on dark backgrounds.
"""
import sys
import os
import json
import csv
import numpy as np
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emojinet.engine import (TextVectorizer, SoftmaxClassifier, ElmanRNN,
                              TextMLP, Evaluator)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ── Color palette: Coral + Slate + Lime on dark ──
BG_DARK    = "#1A1A2E"
BG_PANEL   = "#25253E"
CORAL      = "#FF6B6B"
SLATE      = "#64748B"
LIME       = "#84CC16"
TEAL       = "#2DD4BF"
AMBER      = "#FBBF24"
ROSE       = "#F472B6"
SKY        = "#38BDF8"
VIOLET     = "#A78BFA"
PEACH      = "#FB923C"
MINT       = "#34D399"
WHITE      = "#F1F5F9"
DIM        = "#94A3B8"

CLASS_COLORS = [CORAL, ROSE, SKY, AMBER, LIME, TEAL, VIOLET, PEACH]

VIZ_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "visualizations")
os.makedirs(VIZ_DIR, exist_ok=True)

EMOJI_NAMES = ["laughing", "love", "sad", "fire", "approval", "cool", "celebration", "angry"]
EMOJI_ICONS = ["😂", "❤️", "😢", "🔥", "👍", "😎", "🎉", "😡"]


def _style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(BG_PANEL)
    if title:
        ax.set_title(title, color=WHITE, fontsize=11, fontweight='bold', pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=DIM, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=DIM, fontsize=9)
    ax.tick_params(colors=DIM, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#3D3D5C")


def _save_fig(fig, name):
    fig.savefig(os.path.join(VIZ_DIR, name), dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close(fig)
    print(f"  Saved {name}")


def load_data():
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "emoji_messages.csv")
    messages = []
    with open(data_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            messages.append(row)
    return messages


def main():
    print("=" * 60)
    print("EMOJI TEXT PREDICTOR — Analysis Pipeline")
    print("=" * 60)

    messages = load_data()
    texts = [m["text"] for m in messages]
    labels = [m["label"] for m in messages]
    emojis = [m["emoji"] for m in messages]

    # Encode labels
    label2idx = {name: i for i, name in enumerate(EMOJI_NAMES)}
    y = np.array([label2idx[l] for l in labels])
    n_classes = len(EMOJI_NAMES)
    n_samples = len(texts)

    print(f"\nLoaded {n_samples} messages across {n_classes} emoji classes")

    # ── 1. Class distribution ──
    print("\n── Visualization 1: Emoji Class Distribution ──")
    class_counts = Counter(y)
    counts = [class_counts.get(i, 0) for i in range(n_classes)]

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG_DARK)
    bars = ax.bar(range(n_classes), counts, color=CLASS_COLORS, edgecolor='none', width=0.6)
    ax.set_xticks(range(n_classes))
    ax.set_xticklabels([f"{EMOJI_ICONS[i]}\n{EMOJI_NAMES[i]}" for i in range(n_classes)], color=WHITE, fontsize=9)
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                str(cnt), ha='center', color=WHITE, fontsize=9)
    _style_ax(ax, "Emoji Class Distribution", "Emoji", "Message Count")
    _save_fig(fig, "01_class_distribution.png")

    # ── 2. Message length distribution by class ──
    print("\n── Visualization 2: Message Length by Emoji ──")
    msg_lens = [len(t.split()) for t in texts]

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG_DARK)
    data_by_class = [[msg_lens[i] for i in range(n_samples) if y[i] == k] for k in range(n_classes)]
    parts = ax.violinplot(data_by_class, positions=range(n_classes), showmeans=True, showmedians=True)
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(CLASS_COLORS[i])
        pc.set_alpha(0.7)
    ax.set_xticks(range(n_classes))
    ax.set_xticklabels([f"{EMOJI_ICONS[i]}" for i in range(n_classes)], color=WHITE, fontsize=10)
    _style_ax(ax, "Message Length Distribution by Emoji", "Emoji", "Word Count")
    _save_fig(fig, "02_msg_length_violin.png")

    # ── 3. Top words per class ──
    print("\n── Visualization 3: Top Words Per Emoji Class ──")
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), facecolor=BG_DARK)
    for k in range(n_classes):
        ax = axes[k // 4, k % 4]
        class_texts = [texts[i] for i in range(n_samples) if y[i] == k]
        all_words = []
        for t in class_texts:
            words = t.lower().split()
            all_words.extend([w for w in words if len(w) >= 3])
        word_counts = Counter(all_words)
        top = word_counts.most_common(6)
        if top:
            words_k, counts_k = zip(*top)
        else:
            words_k, counts_k = [], []
        ax.barh(range(len(words_k)), counts_k, color=CLASS_COLORS[k], edgecolor='none', height=0.5)
        ax.set_yticks(range(len(words_k)))
        ax.set_yticklabels(words_k, color=WHITE, fontsize=8)
        ax.invert_yaxis()
        _style_ax(ax, f"{EMOJI_ICONS[k]} {EMOJI_NAMES[k]}")
    fig.suptitle("Top Words per Emoji Class", color=WHITE, fontsize=14, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_fig(fig, "03_top_words_per_class.png")

    # ── Vectorize ──
    print("\n── Vectorizing texts (TF-IDF) ──")
    vectorizer = TextVectorizer(max_features=400, min_df=2, max_df_ratio=0.90, ngram_range=(1, 2))
    X_tfidf = vectorizer.fit_transform(texts)
    V = vectorizer.vocab_size
    print(f"Vocabulary size: {V}")

    # ── 4. TF-IDF feature distribution ──
    print("\n── Visualization 4: TF-IDF Feature Activity ──")
    feature_activity = (X_tfidf != 0).mean(axis=0)  # fraction of docs using each feature

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG_DARK)
    ax.hist(feature_activity, bins=50, color=LIME, edgecolor=BG_PANEL, alpha=0.85)
    ax.axvline(np.median(feature_activity), color=AMBER, linestyle='--', linewidth=2,
               label=f'Median = {np.median(feature_activity):.3f}')
    ax.legend(facecolor=BG_PANEL, edgecolor='#3D3D5C', labelcolor=WHITE, fontsize=9)
    _style_ax(ax, "TF-IDF Feature Document Frequency", "Fraction of Documents", "Count")
    _save_fig(fig, "04_tfidf_feature_activity.png")

    # ── Train-test split ──
    print("\n── Splitting data ──")
    ev = Evaluator()
    train_idx, test_idx = ev.stratified_split(y, test_ratio=0.2, seed=42)
    X_train, X_test = X_tfidf[train_idx], X_tfidf[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    print(f"Train: {len(train_idx)}, Test: {len(test_idx)}")

    # ── 5. t-SNE-like projection (PCA from scratch) ──
    print("\n── Visualization 5: PCA Projection of TF-IDF ──")
    # PCA from scratch
    X_centered = X_tfidf - X_tfidf.mean(axis=0)
    cov = X_centered.T @ X_centered / n_samples
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx_sort = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx_sort]
    eigenvectors = eigenvectors[:, idx_sort]
    X_pca = X_centered @ eigenvectors[:, :2]

    fig, ax = plt.subplots(figsize=(10, 8), facecolor=BG_DARK)
    for k in range(n_classes):
        mask = y == k
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], c=CLASS_COLORS[k], label=f"{EMOJI_ICONS[k]} {EMOJI_NAMES[k]}",
                   alpha=0.6, s=20, edgecolors='none')
    ax.legend(facecolor=BG_PANEL, edgecolor='#3D3D5C', labelcolor=WHITE, fontsize=8, ncol=2)
    _style_ax(ax, "PCA Projection of TF-IDF Vectors", "PC1", "PC2")
    _save_fig(fig, "05_pca_projection.png")

    # ── Train Softmax Classifier ──
    print("\n── Training Softmax Classifier ──")
    softmax = SoftmaxClassifier(n_classes=n_classes, lr=0.05, reg=1e-4, batch_size=32, max_iter=300, seed=42)
    softmax.fit(X_train, y_train, verbose=True)
    y_pred_softmax = softmax.predict(X_test)
    probs_softmax = softmax.predict_proba(X_test)
    acc_softmax = ev.accuracy(y_test, y_pred_softmax)
    per_class_softmax = ev.per_class_metrics(y_test, y_pred_softmax, n_classes)
    f1_softmax = ev.macro_f1(per_class_softmax)
    cm_softmax = ev.confusion_matrix(y_test, y_pred_softmax, n_classes)
    print(f"Softmax: Acc={acc_softmax:.4f}, Macro-F1={f1_softmax:.4f}")

    # ── 6. Confusion matrix (Softmax) ──
    print("\n── Visualization 6: Softmax Confusion Matrix ──")
    fig, ax = plt.subplots(figsize=(9, 8), facecolor=BG_DARK)
    cm_norm = cm_softmax.astype(float) / (cm_softmax.sum(axis=1, keepdims=True) + 1e-10)
    im = ax.imshow(cm_norm, cmap='magma', vmin=0, vmax=1)
    for i in range(n_classes):
        for j in range(n_classes):
            color = WHITE if cm_norm[i, j] < 0.5 else BG_DARK
            ax.text(j, i, str(cm_softmax[i, j]), ha='center', va='center', color=color, fontsize=9)
    ax.set_xticks(range(n_classes))
    ax.set_xticklabels([f"{EMOJI_ICONS[i]}" for i in range(n_classes)], color=WHITE, fontsize=10)
    ax.set_yticks(range(n_classes))
    ax.set_yticklabels([f"{EMOJI_ICONS[i]}" for i in range(n_classes)], color=WHITE, fontsize=10)
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.tick_params(colors=DIM, labelsize=8)
    _style_ax(ax, f"Softmax Confusion Matrix (Acc={acc_softmax:.3f})", "Predicted", "True")
    _save_fig(fig, "06_softmax_confusion.png")

    # ── Train Elman RNN ──
    print("\n── Preparing sequences for Elman RNN ──")
    # Convert each text to a sequence of character-level one-hot or word-level features
    # Use word-level: each word → its TF-IDF component in that doc
    # Simplified: use sliding window of TF-IDF features
    # Actually, let's use word indices → embedding lookup
    # For RNN input, convert each message to a sequence of feature vectors
    # Simple approach: each word maps to its index, use one-hot encoding (small vocab)
    word2idx = {}
    idx2word = {}
    for t in texts:
        for w in t.lower().split():
            if w not in word2idx and len(w) >= 2:
                word2idx[w] = len(word2idx)
                idx2word[word2idx[w]] = w

    # Use smaller embedding for RNN
    rnn_vocab_size = min(len(word2idx), 200)
    rnn_word2idx = {w: i for i, w in enumerate(sorted(word2idx.keys())[:rnn_vocab_size])}
    embed_dim = 32
    hidden_dim = 48
    max_seq_len = 20

    rng = np.random.RandomState(42)
    embedding = rng.randn(rnn_vocab_size, embed_dim) * 0.1

    def text_to_rnn_seq(text):
        tokens = text.lower().split()[:max_seq_len]
        seq = []
        for w in tokens:
            if w in rnn_word2idx:
                seq.append(embedding[rnn_word2idx[w]])
            else:
                seq.append(np.zeros(embed_dim))
        if not seq:
            seq = [np.zeros(embed_dim)]
        return np.array(seq)

    X_rnn_train = [text_to_rnn_seq(texts[i]) for i in train_idx]
    X_rnn_test = [text_to_rnn_seq(texts[i]) for i in test_idx]

    print(f"\n── Training Elman RNN (hidden={hidden_dim}, embed={embed_dim}) ──")
    rnn = ElmanRNN(input_dim=embed_dim, hidden_dim=hidden_dim, n_classes=n_classes,
                   lr=0.003, max_iter=60, seed=42)
    rnn.fit(X_rnn_train, y_train, verbose=True)
    y_pred_rnn = rnn.predict(X_rnn_test)
    acc_rnn = ev.accuracy(y_test, y_pred_rnn)
    per_class_rnn = ev.per_class_metrics(y_test, y_pred_rnn, n_classes)
    f1_rnn = ev.macro_f1(per_class_rnn)
    cm_rnn = ev.confusion_matrix(y_test, y_pred_rnn, n_classes)
    print(f"Elman RNN: Acc={acc_rnn:.4f}, Macro-F1={f1_rnn:.4f}")

    # ── 7. RNN confusion matrix ──
    print("\n── Visualization 7: RNN Confusion Matrix ──")
    fig, ax = plt.subplots(figsize=(9, 8), facecolor=BG_DARK)
    cm_norm_rnn = cm_rnn.astype(float) / (cm_rnn.sum(axis=1, keepdims=True) + 1e-10)
    im = ax.imshow(cm_norm_rnn, cmap='viridis', vmin=0, vmax=1)
    for i in range(n_classes):
        for j in range(n_classes):
            color = WHITE if cm_norm_rnn[i, j] < 0.5 else BG_DARK
            ax.text(j, i, str(cm_rnn[i, j]), ha='center', va='center', color=color, fontsize=9)
    ax.set_xticks(range(n_classes))
    ax.set_xticklabels([f"{EMOJI_ICONS[i]}" for i in range(n_classes)], color=WHITE, fontsize=10)
    ax.set_yticks(range(n_classes))
    ax.set_yticklabels([f"{EMOJI_ICONS[i]}" for i in range(n_classes)], color=WHITE, fontsize=10)
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.tick_params(colors=DIM, labelsize=8)
    _style_ax(ax, f"Elman RNN Confusion Matrix (Acc={acc_rnn:.3f})", "Predicted", "True")
    _save_fig(fig, "07_rnn_confusion.png")

    # ── Train Text MLP ──
    print("\n── Training Text MLP ──")
    mlp = TextMLP(input_dim=V, hidden_dims=(128, 64), n_classes=n_classes,
                  lr=0.01, reg=1e-4, batch_size=32, max_iter=300, seed=42)
    mlp.fit(X_train, y_train, verbose=True)
    y_pred_mlp = mlp.predict(X_test)
    probs_mlp = mlp.predict_proba(X_test)
    acc_mlp = ev.accuracy(y_test, y_pred_mlp)
    per_class_mlp = ev.per_class_metrics(y_test, y_pred_mlp, n_classes)
    f1_mlp = ev.macro_f1(per_class_mlp)
    cm_mlp = ev.confusion_matrix(y_test, y_pred_mlp, n_classes)
    print(f"Text MLP: Acc={acc_mlp:.4f}, Macro-F1={f1_mlp:.4f}")

    # ── 8. Per-class F1 comparison ──
    print("\n── Visualization 8: Per-Class F1 Comparison ──")
    fig, ax = plt.subplots(figsize=(12, 5), facecolor=BG_DARK)
    x = np.arange(n_classes)
    width = 0.25
    f1_s = [m["f1"] for m in per_class_softmax]
    f1_r = [m["f1"] for m in per_class_rnn]
    f1_a = [m["f1"] for m in per_class_mlp]
    ax.bar(x - width, f1_s, width, color=CORAL, label='Softmax', edgecolor='none')
    ax.bar(x, f1_r, width, color=SKY, label='Elman RNN', edgecolor='none')
    ax.bar(x + width, f1_a, width, color=LIME, label='Text MLP', edgecolor='none')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{EMOJI_ICONS[i]}\n{EMOJI_NAMES[i]}" for i in range(n_classes)], color=WHITE, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.legend(facecolor=BG_PANEL, edgecolor='#3D3D5C', labelcolor=WHITE, fontsize=9)
    _style_ax(ax, "Per-Class F1 Score Comparison", "Emoji Class", "F1")
    _save_fig(fig, "08_per_class_f1.png")

    # ── 9. Overall model comparison ──
    print("\n── Visualization 9: Overall Model Comparison ──")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG_DARK)
    models = ['Softmax', 'Elman RNN', 'Text MLP']
    accs = [acc_softmax, acc_rnn, acc_mlp]
    f1s = [f1_softmax, f1_rnn, f1_mlp]
    colors_m = [CORAL, SKY, LIME]

    ax1.bar(models, accs, color=colors_m, edgecolor='none', width=0.5)
    ax1.set_ylim(0, 1.0)
    for i, v in enumerate(accs):
        ax1.text(i, v + 0.02, f"{v:.3f}", ha='center', color=WHITE, fontsize=10)
    _style_ax(ax1, "Accuracy", "Model", "Accuracy")

    ax2.bar(models, f1s, color=colors_m, edgecolor='none', width=0.5)
    ax2.set_ylim(0, 1.0)
    for i, v in enumerate(f1s):
        ax2.text(i, v + 0.02, f"{v:.3f}", ha='center', color=WHITE, fontsize=10)
    _style_ax(ax2, "Macro-F1", "Model", "F1")
    fig.tight_layout()
    _save_fig(fig, "09_model_comparison.png")

    # ── 10. Top discriminative features (Softmax weights) ──
    print("\n── Visualization 10: Top Discriminative Features ──")
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), facecolor=BG_DARK)
    W = softmax.W  # (V, K)
    for k in range(n_classes):
        ax = axes[k // 4, k % 4]
        top_feat_idx = np.argsort(np.abs(W[:, k]))[::-1][:6]
        feat_names = [vectorizer.id2word.get(i, f"f{i}") for i in top_feat_idx]
        feat_weights = W[top_feat_idx, k]
        colors_bar = [CORAL if w > 0 else SKY for w in feat_weights]
        ax.barh(range(len(feat_names)), feat_weights, color=colors_bar, edgecolor='none', height=0.5)
        ax.set_yticks(range(len(feat_names)))
        ax.set_yticklabels(feat_names, color=WHITE, fontsize=8)
        ax.invert_yaxis()
        _style_ax(ax, f"{EMOJI_ICONS[k]} {EMOJI_NAMES[k]}")
    fig.suptitle("Top Discriminative Features (Softmax Weights)", color=WHITE, fontsize=13, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_fig(fig, "10_discriminative_features.png")

    # ── 11. Prediction probability distribution ──
    print("\n── Visualization 11: Prediction Confidence Distribution ──")
    max_probs_softmax = probs_softmax.max(axis=1)
    max_probs_mlp = probs_mlp.max(axis=1)

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG_DARK)
    ax.hist(max_probs_softmax, bins=30, alpha=0.7, color=CORAL, label='Softmax', edgecolor=BG_PANEL)
    ax.hist(max_probs_mlp, bins=30, alpha=0.7, color=LIME, label='Text MLP', edgecolor=BG_PANEL)
    ax.legend(facecolor=BG_PANEL, edgecolor='#3D3D5C', labelcolor=WHITE, fontsize=9)
    _style_ax(ax, "Prediction Confidence Distribution (Test Set)", "Max Predicted Probability", "Count")
    _save_fig(fig, "11_confidence_dist.png")

    # ── 12. MLP hidden layer activations ──
    print("\n── Visualization 12: MLP Hidden Layer Activations ──")
    hidden_acts = mlp.get_hidden_activations(X_test[:50])  # (50, 64)
    # Cluster by true label
    fig, ax = plt.subplots(figsize=(12, 6), facecolor=BG_DARK)
    # Sort by true label for visualization
    sort_idx = np.argsort(y_test[:50])
    sorted_acts = hidden_acts[sort_idx]
    sorted_labels = y_test[:50][sort_idx]
    im = ax.imshow(sorted_acts.T, aspect='auto', cmap='inferno', interpolation='nearest', vmin=0)
    # Add label separators
    for k in range(n_classes):
        count = (sorted_labels == k).sum()
        if count > 0:
            pos = (sorted_labels <= k).sum() - 0.5
            if k > 0:
                ax.axvline(x=(sorted_labels < k).sum() - 0.5, color=WHITE, linewidth=0.5, alpha=0.3)
    ax.set_xlabel("Test Document (sorted by class)", color=DIM, fontsize=9)
    ax.set_ylabel("Hidden Unit", color=DIM, fontsize=9)
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.tick_params(colors=DIM, labelsize=8)
    _style_ax(ax, "MLP Hidden Layer Activations (50 Test Docs)")
    _save_fig(fig, "12_mlp_hidden_activations.png")

    # ── 13. Misclassification analysis ──
    print("\n── Visualization 13: Misclassification Patterns ──")
    wrong = y_test != y_pred_softmax
    wrong_pairs = Counter()
    for i in range(len(y_test)):
        if wrong[i]:
            wrong_pairs[(EMOJI_NAMES[y_test[i]], EMOJI_NAMES[y_pred_softmax[i]])] += 1

    top_errors = wrong_pairs.most_common(15)
    if top_errors:
        labels_err, counts_err = zip(*top_errors)
        labels_str = [f"{a}→{b}" for a, b in labels_err]
    else:
        labels_str, counts_err = [], []

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG_DARK)
    ax.barh(range(len(labels_str)), counts_err, color=PEACH, edgecolor='none', height=0.6)
    ax.set_yticks(range(len(labels_str)))
    ax.set_yticklabels(labels_str, color=WHITE, fontsize=8)
    ax.invert_yaxis()
    _style_ax(ax, "Top Misclassification Patterns (Softmax)", "Count", "True → Predicted")
    _save_fig(fig, "13_misclassification_patterns.png")

    # ── Results Summary ──
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"\nDataset: {n_samples} messages, {n_classes} emoji classes, {V} TF-IDF features")
    print(f"Train/Test: {len(train_idx)}/{len(test_idx)}")
    print(f"\nSoftmax Classifier:")
    print(f"  Accuracy: {acc_softmax:.4f}")
    print(f"  Macro-F1: {f1_softmax:.4f}")
    print(f"\nElman RNN (hidden={hidden_dim}, embed={embed_dim}):")
    print(f"  Accuracy: {acc_rnn:.4f}")
    print(f"  Macro-F1: {f1_rnn:.4f}")
    print(f"\nText MLP (128-64 ReLU):")
    print(f"  Accuracy: {acc_mlp:.4f}")
    print(f"  Macro-F1: {f1_mlp:.4f}")

    # ── Save metrics ──
    def _to_native(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: _to_native(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_to_native(v) for v in obj]
        return obj

    metrics = _to_native({
        "dataset": {"n_samples": n_samples, "n_classes": n_classes, "vocab_size": V,
                     "train_size": len(train_idx), "test_size": len(test_idx)},
        "softmax": {"accuracy": acc_softmax, "macro_f1": f1_softmax,
                    "per_class": [{"precision": m["precision"], "recall": m["recall"], "f1": m["f1"]}
                                  for m in per_class_softmax]},
        "elman_rnn": {"accuracy": acc_rnn, "macro_f1": f1_rnn,
                      "hidden_dim": hidden_dim, "embed_dim": embed_dim,
                      "per_class": [{"precision": m["precision"], "recall": m["recall"], "f1": m["f1"]}
                                    for m in per_class_rnn]},
        "text_mlp": {"accuracy": acc_mlp, "macro_f1": f1_mlp,
                     "hidden_dims": [128, 64],
                     "per_class": [{"precision": m["precision"], "recall": m["recall"], "f1": m["f1"]}
                                   for m in per_class_mlp]},
    })

    metrics_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")
    print(f"Visualizations saved to {VIZ_DIR}")

    return metrics


if __name__ == "__main__":
    main()
