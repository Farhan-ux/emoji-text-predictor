# Emoji Text Predictor

> **Predict the emoji from what people type.** Three from-scratch models — Softmax, Elman RNN, 2-layer MLP — race to decode sentiment, context, and vibes from 1,285 text messages.

Ever wonder why your phone suggests 😂 after "I can't even" but ❤️ after "you mean everything"? This project reverse-engineers that intuition with pure NumPy. No PyTorch. No TensorFlow. No scikit-learn. Every gradient is handwritten.

---

## The Task

Given a text message, predict which of 8 emoji classes it maps to:

| Emoji | Label | Sample Trigger |
|:-----:|-------|---------------|
| 😂 | laughing | "lmao stop", "literally dying", "can't breathe" |
| ❤️ | love | "you mean the world", "my heart is full" |
| 😢 | sad | "feeling so down", "my heart is shattered" |
| 🔥 | fire | "absolute beast mode", "setting the stage on fire" |
| 👍 | approval | "sounds good to me", "that's a solid plan" |
| 😎 | cool | "keeping it chill", "handling it like a boss" |
| 🎉 | celebration | "we did it team", "time to celebrate" |
| 😡 | angry | "this is outrageous", "I've had it with this" |

---

## Project Structure

```
emoji-text-predictor/
├── data/
│   └── emoji_messages.csv       # 1,285 labeled text-emoji pairs
├── emojinet/
│   ├── __init__.py
│   └── engine.py                # TextVectorizer, Softmax, ElmanRNN, TextMLP, Evaluator
├── visualizations/               # 13 PNG figures
├── analysis.py                   # Full pipeline: vectorize → train → evaluate → visualize
├── generate_data.py              # Synthetic data generator
├── metrics.json                  # Quantitative results
└── README.md
```

---

## Models (All From Scratch)

### 1. Softmax Classifier (Multinomial Logistic Regression)

The baseline. Directly maps TF-IDF features to class probabilities:

```
p(y=k | x) = exp(w_k^T x + b_k) / Σ_j exp(w_j^T x + b_j)
```

Trained with mini-batch SGD + L2 regularization. Clean, fast, and surprisingly hard to beat on bag-of-words features.

### 2. Elman RNN

A recurrent network that processes text as a word-by-word sequence:

```
h_t = tanh(W_xh^T x_t + W_hh^T h_{t-1} + b_h)
y = softmax(W_hy^T h_T + b_y)
```

Each word maps to a 32-dim random embedding. Hidden state (48 units) accumulates context across the sentence. Trained with full BPTT and gradient clipping (‖g‖ ≤ 5.0).

This is where things get interesting: the RNN has to *learn* sequential patterns from scratch with random (not pretrained) embeddings, making it a genuine test of architectural advantage vs. feature engineering.

### 3. Text MLP (2-layer ReLU)

```
Input(400) → Dense(128, ReLU) → Dense(64, ReLU) → Softmax(8)
```

He-initialized, mini-batch SGD, cross-entropy + L2. The extra hidden layer gives it non-linear decision boundaries that the Softmax classifier can't express.

---

## Key Implementation Details

- **TF-IDF from scratch**: Unigram + bigram features, document-frequency filtering (min_df=2, max_df=90%), IDF weighting, L2 normalization. 400 features selected by document frequency.
- **Stratified split**: 80/20 train/test split preserving class proportions.
- **PCA from scratch**: Eigenvalue decomposition of the covariance matrix for 2D projection (no sklearn.decomposition.PCA).
- **All metrics from scratch**: Confusion matrix, per-class precision/recall/F1, macro-F1.

---

## Results

| Model | Accuracy | Macro-F1 | Key Strength |
|-------|----------|----------|--------------|
| Softmax | 0.957 | 0.957 | Best baseline — TF-IDF features are already very discriminative |
| Elman RNN | 0.518 | 0.529 | Captures some sequential patterns but limited by random embeddings |
| Text MLP | **0.972** | **0.973** | Non-linear boundaries squeeze out extra 1.5% over Softmax |

**Takeaway**: TF-IDF features are so strong for this task that the linear Softmax classifier nearly matches the 2-layer MLP. The RNN's 51.8% accuracy reflects the difficulty of learning word embeddings from scratch in a small-data regime — with only 1,032 training examples, there's not enough signal to learn good representations from random initialization.

---

## Visualizations (13 Figures)

All figures use a **coral + slate + lime** palette on dark (#1A1A2E) backgrounds.

| # | Figure | What It Shows |
|---|--------|---------------|
| 01 | Emoji Class Distribution | Bar chart of messages per emoji |
| 02 | Message Length by Emoji | Violin plot: word count distribution per class |
| 03 | Top Words per Emoji | 8-panel: most frequent words per emoji class |
| 04 | TF-IDF Feature Activity | Histogram: how many docs use each feature |
| 05 | PCA Projection | 2D scatter of TF-IDF vectors colored by emoji |
| 06 | Softmax Confusion Matrix | Normalized CM with raw counts |
| 07 | RNN Confusion Matrix | Where the RNN gets confused |
| 08 | Per-Class F1 Comparison | Side-by-side bars for all 3 models |
| 09 | Model Comparison | Accuracy + Macro-F1 overview |
| 10 | Discriminative Features | Softmax weight magnitudes per class (8-panel) |
| 11 | Prediction Confidence | Max predicted probability distributions |
| 12 | MLP Hidden Activations | Heatmap of hidden layer activations sorted by class |
| 13 | Misclassification Patterns | Most common true→predicted error pairs |

---

## Quick Start

```bash
# Generate synthetic emoji message data
python generate_data.py

# Run full analysis (vectorize → train 3 models → evaluate → 13 visualizations)
python analysis.py

# Outputs:
#   visualizations/*.png  (13 figures)
#   metrics.json          (quantitative results)
```

---

## Dependencies

- **NumPy** — all core math (softmax, RNN BPTT, MLP backprop, TF-IDF, PCA)
- **Matplotlib** — visualization
- **csv, re, collections** — data I/O and text processing

Zero deep learning frameworks. Zero sklearn. Zero pretrained models.

---

## Design Rationale

- **Asymmetric class distribution**: Message counts vary across emojis (147–174 per class) with intentional randomness, preventing the model from relying on uniform priors.
- **Ambiguous messages**: 15 cross-over messages like "that was so bad it's good" (😂) and "love hurts sometimes" (😢) test whether models can resolve genuine ambiguity.
- **Bigrams**: The TF-IDF vectorizer includes unigram + bigram features, capturing phrases like "can't_stop" and "so_much" that unigrams alone would miss.
- **Random embeddings for RNN**: Rather than using pretrained word2vec/GloVe, the RNN starts with random embeddings — a harder but more honest test of what the architecture can learn from the data alone.
- **Gradient clipping in RNN**: Without it, exploding gradients make training unstable. The clip value of 5.0 was chosen empirically to balance stability and learning speed.

---

*Built with emojinet v1.0.0 — emoji prediction from scratch.*
