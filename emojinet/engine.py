"""
Core engine for emoji prediction: Softmax, Elman RNN, Attention BoW — all from scratch.

No sklearn. No PyTorch. Pure NumPy.
"""
import numpy as np
import re
from collections import Counter


# ---------------------------------------------------------------------------
# Text Vectorizer (TF-IDF from scratch)
# ---------------------------------------------------------------------------

class TextVectorizer:
    """Build TF-IDF vectors from text. Handles tokenization, vocabulary, IDF."""

    STOPWORDS = frozenset([
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
        "been", "being", "have", "has", "had", "do", "does", "did", "will",
        "would", "could", "should", "may", "might", "shall", "can", "not",
        "this", "that", "these", "those", "it", "its", "we", "our", "us",
        "they", "them", "their", "he", "she", "his", "her", "you", "your",
        "i", "me", "my", "which", "who", "whom", "what", "where", "when",
        "how", "all", "each", "every", "both", "few", "more", "most", "other",
        "some", "such", "no", "nor", "only", "own", "same", "so", "than",
        "too", "very", "just", "because", "if", "then", "while", "about",
        "up", "out", "off", "over", "under", "again", "further", "once",
    ])

    def __init__(self, max_features=500, min_df=2, max_df_ratio=0.90, ngram_range=(1, 2)):
        self.max_features = max_features
        self.min_df = min_df
        self.max_df_ratio = max_df_ratio
        self.ngram_range = ngram_range
        self.vocab = {}
        self.id2word = {}
        self.idf = None

    def tokenize(self, text):
        text = text.lower()
        text = re.sub(r'[^a-z\s]', ' ', text)
        tokens = [t for t in text.split() if len(t) >= 2 and t not in self.STOPWORDS]
        return tokens

    def _make_ngrams(self, tokens):
        ngrams = []
        for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
            for i in range(len(tokens) - n + 1):
                ngrams.append("_".join(tokens[i:i+n]))
        return ngrams

    def fit_transform(self, texts):
        """Build vocabulary and IDF, return TF-IDF matrix (n_docs, V)."""
        tokenized = [self._make_ngrams(self.tokenize(t)) for t in texts]
        n_docs = len(texts)

        # Document frequency
        df = Counter()
        for tokens in tokenized:
            for w in set(tokens):
                df[w] += 1

        max_df = int(n_docs * self.max_df_ratio)
        candidates = [(w, c) for w, c in df.items() if c >= self.min_df and c <= max_df]
        candidates.sort(key=lambda x: -x[1])
        candidates = candidates[:self.max_features]

        self.vocab = {w: i for i, (w, c) in enumerate(candidates)}
        self.id2word = {i: w for i, (w, c) in enumerate(candidates)}
        V = len(self.vocab)

        # IDF = log(N / df) + 1
        self.idf = np.zeros(V)
        for w, idx in self.vocab.items():
            self.idf[idx] = np.log(n_docs / df[w]) + 1

        # Build TF-IDF matrix
        X = np.zeros((n_docs, V))
        for d, tokens in enumerate(tokenized):
            for w in tokens:
                if w in self.vocab:
                    X[d, self.vocab[w]] += 1
            # L2-normalize TF
            row_norm = np.linalg.norm(X[d])
            if row_norm > 0:
                X[d] /= row_norm

        X = X * self.idf[None, :]

        # L2-normalize final
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1
        X /= norms

        return X

    def transform(self, texts):
        """Transform new texts using existing vocabulary and IDF."""
        tokenized = [self._make_ngrams(self.tokenize(t)) for t in texts]
        V = len(self.vocab)
        n_docs = len(texts)
        X = np.zeros((n_docs, V))
        for d, tokens in enumerate(tokenized):
            for w in tokens:
                if w in self.vocab:
                    X[d, self.vocab[w]] += 1
            row_norm = np.linalg.norm(X[d])
            if row_norm > 0:
                X[d] /= row_norm
        X = X * self.idf[None, :]
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1
        X /= norms
        return X

    @property
    def vocab_size(self):
        return len(self.vocab)


# ---------------------------------------------------------------------------
# Softmax (Multinomial Logistic) Classifier
# ---------------------------------------------------------------------------

class SoftmaxClassifier:
    """
    Multi-class softmax classifier trained with mini-batch SGD.

    p(y=k|x) = exp(w_k^T x + b_k) / sum_j exp(w_j^T x + b_j)
    Loss: cross-entropy with L2 regularization.
    """

    def __init__(self, n_classes, lr=0.01, reg=1e-4, batch_size=64, max_iter=300, seed=42):
        self.n_classes = n_classes
        self.lr = lr
        self.reg = reg
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.seed = seed
        self.W = None
        self.b = None

    def _softmax(self, logits):
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_z = np.exp(shifted)
        return exp_z / exp_z.sum(axis=1, keepdims=True)

    def fit(self, X, y, verbose=True):
        rng = np.random.RandomState(self.seed)
        n, d = X.shape
        K = self.n_classes

        self.W = rng.randn(d, K) * 0.01
        self.b = np.zeros(K)

        for it in range(self.max_iter):
            indices = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                batch_idx = indices[start:start + self.batch_size]
                Xb = X[batch_idx]
                yb = y[batch_idx]

                logits = Xb @ self.W + self.b
                probs = self._softmax(logits)

                # One-hot
                onehot = np.zeros_like(probs)
                onehot[np.arange(len(yb)), yb] = 1.0

                grad = probs - onehot  # (batch, K)
                dW = Xb.T @ grad / len(yb) + self.reg * self.W
                db = grad.mean(axis=0)

                self.W -= self.lr * dW
                self.b -= self.lr * db

            if verbose and (it + 1) % 50 == 0:
                logits_all = X @ self.W + self.b
                probs_all = self._softmax(logits_all)
                loss = -np.log(probs_all[np.arange(n), y] + 1e-10).mean()
                pred = probs_all.argmax(axis=1)
                acc = (pred == y).mean()
                print(f"  Softmax iter {it+1}/{self.max_iter}, loss={loss:.4f}, acc={acc:.4f}")

        return self

    def predict_proba(self, X):
        logits = X @ self.W + self.b
        return self._softmax(logits)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


# ---------------------------------------------------------------------------
# Elman RNN (from scratch)
# ---------------------------------------------------------------------------

class ElmanRNN:
    """
    Simple Elman RNN for text classification.

    Architecture:
      h_t = tanh(W_hh @ h_{t-1} + W_xh @ x_t + b_h)
      y = softmax(W_hy @ h_T + b_y)   (use last hidden state)

    Trained with truncated BPTT using SGD.
    """

    def __init__(self, input_dim, hidden_dim, n_classes, lr=0.005, max_iter=100, seed=42):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_classes = n_classes
        self.lr = lr
        self.max_iter = max_iter
        self.seed = seed

        rng = np.random.RandomState(seed)
        scale_h = np.sqrt(2.0 / (hidden_dim + input_dim))
        scale_o = np.sqrt(2.0 / (hidden_dim + n_classes))

        self.W_xh = rng.randn(input_dim, hidden_dim) * scale_h
        self.W_hh = rng.randn(hidden_dim, hidden_dim) * scale_h * 0.5
        self.b_h = np.zeros(hidden_dim)
        self.W_hy = rng.randn(hidden_dim, n_classes) * scale_o
        self.b_y = np.zeros(n_classes)

    def _forward(self, x_seq):
        """Forward pass through sequence. Returns (hiddens, logits)."""
        T = len(x_seq)
        h = np.zeros(self.hidden_dim)
        hiddens = [h.copy()]
        for t in range(T):
            h = np.tanh(self.W_xh.T @ x_seq[t] + self.W_hh.T @ h + self.b_h)
            hiddens.append(h.copy())
        logits = self.W_hy.T @ h + self.b_y
        return hiddens, logits

    def _softmax(self, z):
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def fit(self, X_sequences, y, verbose=True):
        """
        Train on padded sequences.

        Parameters
        ----------
        X_sequences : list of ndarray
            Each element is (seq_len, input_dim).
        y : ndarray of int
            Class labels.
        """
        n = len(X_sequences)
        K = self.n_classes
        H = self.hidden_dim

        for it in range(self.max_iter):
            indices = np.random.permutation(n)
            correct = 0
            for idx in indices:
                x_seq = X_sequences[idx]
                target = y[idx]
                T = len(x_seq)

                # Forward
                hiddens, logits = self._forward(x_seq)
                probs = self._softmax(logits)

                pred = probs.argmax()
                if pred == target:
                    correct += 1

                # Loss gradient: dL/d(logits) = probs - onehot
                d_logits = probs.copy()
                d_logits[target] -= 1.0

                # Output layer gradients
                d_W_hy = hiddens[-1][:, None] @ d_logits[None, :]
                d_b_y = d_logits

                # Backprop through time
                d_h = self.W_hy @ d_logits  # (H,)
                d_W_xh = np.zeros_like(self.W_xh)
                d_W_hh = np.zeros_like(self.W_hh)
                d_b_h = np.zeros_like(self.b_h)

                for t in range(T - 1, -1, -1):
                    # tanh derivative
                    d_h_raw = d_h * (1 - hiddens[t + 1] ** 2)

                    d_W_xh += x_seq[t][:, None] @ d_h_raw[None, :]
                    if t > 0:
                        d_W_hh += hiddens[t][:, None] @ d_h_raw[None, :]
                    d_b_h += d_h_raw

                    # Propagate to previous hidden
                    d_h = self.W_hh @ d_h_raw

                # Gradient clipping
                clip_val = 5.0
                for g in [d_W_xh, d_W_hh, d_W_hy, d_b_h, d_b_y]:
                    np.clip(g, -clip_val, clip_val, out=g)

                # Update
                self.W_xh -= self.lr * d_W_xh
                self.W_hh -= self.lr * d_W_hh
                self.b_h -= self.lr * d_b_h
                self.W_hy -= self.lr * d_W_hy
                self.b_y -= self.lr * d_b_y

            if verbose and (it + 1) % 10 == 0:
                acc = correct / n
                print(f"  Elman RNN iter {it+1}/{self.max_iter}, train acc={acc:.4f}")

        return self

    def predict(self, X_sequences):
        preds = []
        for x_seq in X_sequences:
            _, logits = self._forward(x_seq)
            preds.append(logits.argmax())
        return np.array(preds)

    def predict_proba(self, X_sequences):
        probs = []
        for x_seq in X_sequences:
            _, logits = self._forward(x_seq)
            probs.append(self._softmax(logits))
        return np.array(probs)


# ---------------------------------------------------------------------------
# Attention Bag-of-Words
# ---------------------------------------------------------------------------

class TextMLP:
    """
    2-hidden-layer MLP for text classification with ReLU activation.

    Architecture: Input → Dense(ReLU) → Dense(ReLU) → Softmax

    Trained with mini-batch SGD + L2 regularization.
    """

    def __init__(self, input_dim, hidden_dims, n_classes, lr=0.01, reg=1e-4,
                 batch_size=64, max_iter=300, seed=42):
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.n_classes = n_classes
        self.lr = lr
        self.reg = reg
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.seed = seed

        rng = np.random.RandomState(seed)
        dims = [input_dim] + list(hidden_dims) + [n_classes]
        self.weights = []
        self.biases = []
        for i in range(len(dims) - 1):
            scale = np.sqrt(2.0 / dims[i])
            self.weights.append(rng.randn(dims[i], dims[i+1]) * scale)
            self.biases.append(np.zeros(dims[i+1]))

    def _softmax(self, logits):
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_z = np.exp(shifted)
        return exp_z / exp_z.sum(axis=1, keepdims=True)

    def _forward_batch(self, X):
        """Forward pass, returns (activations_list, pre_activations_list)."""
        activations = [X]
        pre_activations = []
        h = X
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = h @ W + b
            pre_activations.append(z)
            if i < len(self.weights) - 1:
                h = np.maximum(0, z)  # ReLU
            else:
                h = self._softmax(z)
            activations.append(h)
        return activations, pre_activations

    def fit(self, X, y, verbose=True):
        n = X.shape[0]
        K = self.n_classes
        rng = np.random.RandomState(self.seed)

        for it in range(self.max_iter):
            indices = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                batch_idx = indices[start:start + self.batch_size]
                Xb = X[batch_idx]
                yb = y[batch_idx]
                bs = len(yb)

                # Forward
                activations, pre_activations = self._forward_batch(Xb)
                probs = activations[-1]

                # Output gradient
                onehot = np.zeros_like(probs)
                onehot[np.arange(bs), yb] = 1.0
                delta = probs - onehot  # (bs, K)

                # Backprop
                for i in range(len(self.weights) - 1, -1, -1):
                    dW = activations[i].T @ delta / bs + self.reg * self.weights[i]
                    db = delta.mean(axis=0)
                    if i > 0:
                        delta = (delta @ self.weights[i].T) * (pre_activations[i-1] > 0).astype(float)
                    self.weights[i] -= self.lr * dW
                    self.biases[i] -= self.lr * db

            if verbose and (it + 1) % 50 == 0:
                activations, _ = self._forward_batch(X)
                probs_all = activations[-1]
                loss = -np.log(probs_all[np.arange(n), y] + 1e-10).mean()
                pred = probs_all.argmax(axis=1)
                acc = (pred == y).mean()
                print(f"  MLP iter {it+1}/{self.max_iter}, loss={loss:.4f}, acc={acc:.4f}")

        return self

    def predict_proba(self, X):
        activations, _ = self._forward_batch(X)
        return activations[-1]

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def get_hidden_activations(self, X):
        """Get second hidden layer activations for visualization."""
        activations, _ = self._forward_batch(X)
        return activations[-2]  # last hidden layer before softmax


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class Evaluator:
    """Classification metrics: accuracy, per-class, confusion matrix, macro-F1."""

    @staticmethod
    def accuracy(y_true, y_pred):
        return (y_true == y_pred).mean()

    @staticmethod
    def per_class_metrics(y_true, y_pred, n_classes):
        """Precision, recall, F1 per class."""
        metrics = []
        for k in range(n_classes):
            tp = ((y_pred == k) & (y_true == k)).sum()
            fp = ((y_pred == k) & (y_true != k)).sum()
            fn = ((y_pred != k) & (y_true == k)).sum()
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            metrics.append({"precision": prec, "recall": rec, "f1": f1, "support": (y_true == k).sum()})
        return metrics

    @staticmethod
    def confusion_matrix(y_true, y_pred, n_classes):
        cm = np.zeros((n_classes, n_classes), dtype=np.int32)
        for t, p in zip(y_true, y_pred):
            cm[t, p] += 1
        return cm

    @staticmethod
    def macro_f1(per_class):
        return np.mean([m["f1"] for m in per_class])

    @staticmethod
    def stratified_split(y, test_ratio=0.2, seed=42):
        """Stratified train-test split."""
        rng = np.random.RandomState(seed)
        train_idx, test_idx = [], []
        for label in np.unique(y):
            idx = np.where(y == label)[0]
            rng.shuffle(idx)
            n_test = max(1, int(len(idx) * test_ratio))
            test_idx.extend(idx[:n_test])
            train_idx.extend(idx[n_test:])
        return np.array(train_idx), np.array(test_idx)
