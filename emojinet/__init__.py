"""
emojinet — Emoji prediction from text context.

Implements Softmax classifier, Elman RNN, and Text MLP
from scratch using NumPy.
"""

from .engine import TextVectorizer, SoftmaxClassifier, ElmanRNN, TextMLP, Evaluator

__version__ = "1.0.0"
