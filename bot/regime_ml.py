"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from bot.config import CONFIG

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'regime_model.joblib')

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

def _features(df):
    df = df.copy()
    df['ema50'] = df['c'].ewm(span=50).mean()
    df['ema200'] = df['c'].ewm(span=200).mean()
    df['mom'] = df['c'] - df['c'].shift(5)
    df = df.dropna()
    X = df[['ema50','ema200','mom']].values
    return X, df

def train_regime_model(df, save=True):
    """Train a simple regime classifier. Labels: 1 = bullish, 0 = bearish/neutral."""
    X, dff = _features(df)
    # simple label: bullish when ema50>ema200 and momentum>0
    y = ((dff['ema50']>dff['ema200']) & (dff['mom']>0)).astype(int).values

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)

    if save:
        joblib.dump(clf, MODEL_PATH)

    return clf

def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

def predict_regime(df, model=None):
    """Return 1 for bullish regime, 0 otherwise."""
    if model is None:
        model = load_model()
    X, _ = _features(df)
    if model is None:
        # fallback: heuristic
        from bot.strategy import score
        r = df.iloc[-1]
        return 1 if score(r) >= 2 else 0
    preds = model.predict(X)
    return preds[-1]
"""