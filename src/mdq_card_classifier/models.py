"""Model training, PU Bagging ensemble, evaluation metrics, and proxy heuristics."""

from __future__ import annotations

from typing import Iterable, Sequence

import category_encoders as ce
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .constants import (
    ALL_FEATURES,
    B2B_MCC,
    CAT_FEATURE,
    CLEAN_FEATURES,
    MAIN_PU_COL,
    N_BAGS,
    RANDOM_STATE,
    REF_CONCENTRATION_INDEX,
    TARGET_HIDDEN_CARDS,
)


def best_f1_threshold(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    grid: np.ndarray | None = None,
) -> tuple[float, float]:
    """Grid-search probability threshold maximizing binary F1."""
    thresholds = np.linspace(0.05, 0.95, 91) if grid is None else grid
    scores = [
        f1_score(y_true, (y_proba > t).astype(int), zero_division=0)
        for t in thresholds
    ]
    best_idx = int(np.argmax(scores))
    return float(thresholds[best_idx]), float(scores[best_idx])


def evaluate_predictions(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Compute binary classification metrics at a given threshold."""
    y_pred = (y_proba > threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_binary": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
    }


def _build_woe_transformer(features: Sequence[str], cat_feature: str = CAT_FEATURE) -> ColumnTransformer:
    num_features = [f for f in features if f != cat_feature]
    transformers: list[tuple[str, object, list[str]]] = []
    if cat_feature in features:
        transformers.append(("woe", ce.WOEEncoder(), [cat_feature]))
    transformers.append(("num", "passthrough", num_features))
    return ColumnTransformer(transformers)


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    features: Sequence[str] = CLEAN_FEATURES,
    random_state: int = RANDOM_STATE,
) -> tuple[Pipeline, float, float]:
    """Train WOE + StandardScaler + LogisticRegression baseline and tune threshold on val."""
    feature_list = list(features)
    pipe = Pipeline(
        [
            ("pre", _build_woe_transformer(feature_list)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=random_state)),
        ]
    )
    pipe.fit(X_train[feature_list], y_train)
    val_proba = pipe.predict_proba(X_val[feature_list])[:, 1]
    threshold, val_f1 = best_f1_threshold(y_val, val_proba)
    return pipe, threshold, val_f1


def fit_woe_encoder(X_train: pd.DataFrame, y_train: pd.Series) -> ce.WOEEncoder:
    """Fit a standalone WOEEncoder on the categorical dominant_mcc column."""
    return ce.WOEEncoder(cols=[CAT_FEATURE]).fit(X_train[[CAT_FEATURE]], y_train)


def apply_woe_encoder(
    df: pd.DataFrame,
    encoder: ce.WOEEncoder,
    features: Sequence[str],
) -> pd.DataFrame:
    """Transform dominant_mcc with a pre-fitted WOEEncoder."""
    out = df[list(features)].copy()
    if CAT_FEATURE in features:
        out[CAT_FEATURE] = encoder.transform(df[[CAT_FEATURE]])[CAT_FEATURE]
    return out


def train_naive_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    features: Sequence[str] = ALL_FEATURES,
    random_state: int = RANDOM_STATE,
    n_estimators: int = 1000,
    learning_rate: float = 0.05,
    num_leaves: int = 31,
    early_stopping_rounds: int = 50,
) -> tuple[lgb.LGBMClassifier, ce.WOEEncoder, float, float]:
    """Train standard binary LightGBM with early stopping on validation AUC."""
    feature_list = list(features)
    encoder = fit_woe_encoder(X_train, y_train)
    X_tr_enc = apply_woe_encoder(X_train, encoder, feature_list)
    X_va_enc = apply_woe_encoder(X_val, encoder, feature_list)

    clf = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        random_state=random_state,
        verbosity=-1,
    )
    clf.fit(
        X_tr_enc,
        y_train,
        eval_set=[(X_va_enc, y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )
    val_proba = clf.predict_proba(X_va_enc)[:, 1]
    threshold, val_f1 = best_f1_threshold(y_val, val_proba)
    return clf, encoder, threshold, val_f1


def _fit_pu_bag(
    X_pos: pd.DataFrame,
    X_neg: pd.DataFrame,
    features: Sequence[str],
    *,
    random_state: int,
    n_estimators: int,
    num_leaves: int,
    learning_rate: float,
) -> Pipeline:
    n_pos = len(X_pos)
    n_neg = len(X_neg)
    X_bag = pd.concat([X_pos, X_neg], ignore_index=True)
    y_bag = np.array([1] * n_pos + [0] * n_neg)

    model = Pipeline(
        [
            ("pre", _build_woe_transformer(features)),
            (
                "clf",
                lgb.LGBMClassifier(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    num_leaves=num_leaves,
                    random_state=random_state,
                    verbosity=-1,
                ),
            ),
        ]
    )
    model.fit(X_bag, y_bag)
    return model


def train_bagging_pu(
    X_pos: pd.DataFrame,
    X_unl: pd.DataFrame,
    *,
    features: Sequence[str] = CLEAN_FEATURES,
    n_bags: int = N_BAGS,
    random_state: int = RANDOM_STATE,
    n_estimators: int = 200,
    num_leaves: int = 31,
    learning_rate: float = 0.05,
) -> list[Pipeline]:
    """Train Bagging PU Learning ensemble (Mordelet & Vert, 2014)."""
    if n_bags <= 0:
        raise ValueError("n_bags must be a positive integer.")
    if len(X_pos) == 0 or len(X_unl) == 0:
        raise ValueError("X_pos and X_unl must be non-empty.")

    feature_list = list(features)
    X_pos_r = X_pos[feature_list].reset_index(drop=True)
    X_unl_r = X_unl[feature_list].reset_index(drop=True)

    rng = np.random.RandomState(random_state)
    n_pos = len(X_pos_r)
    replace = len(X_unl_r) < n_pos
    models: list[Pipeline] = []

    for bag in range(n_bags):
        neg_idx = rng.choice(len(X_unl_r), size=n_pos, replace=replace)
        X_neg = X_unl_r.iloc[neg_idx].reset_index(drop=True)
        model = _fit_pu_bag(
            X_pos=X_pos_r,
            X_neg=X_neg,
            features=feature_list,
            random_state=random_state + bag,
            n_estimators=n_estimators,
            num_leaves=num_leaves,
            learning_rate=learning_rate,
        )
        models.append(model)

    return models


def predict_bagging_pu(
    models: Sequence[Pipeline],
    X: pd.DataFrame,
    features: Sequence[str] = CLEAN_FEATURES,
) -> np.ndarray:
    """Average predicted business probabilities across all PU bags."""
    if not models:
        raise ValueError("models sequence must be non-empty.")
    X_f = X[list(features)].reset_index(drop=True)
    all_probas = np.zeros((len(models), len(X_f)), dtype=float)
    for idx, model in enumerate(models):
        all_probas[idx] = model.predict_proba(X_f)[:, 1]
    return all_probas.mean(axis=0)


def extract_bag_importances(
    models: Sequence[Pipeline],
    features: Sequence[str] = CLEAN_FEATURES,
) -> pd.DataFrame:
    """Aggregate LightGBM split feature importances and CV across PU bags."""
    cat_f = CAT_FEATURE if CAT_FEATURE in features else None
    num_f = [f for f in features if f != CAT_FEATURE]
    feat_names = ([cat_f] if cat_f else []) + num_f

    all_imp = np.array([m.named_steps["clf"].feature_importances_ for m in models], dtype=float)
    mean_imp = all_imp.mean(axis=0)
    std_imp = all_imp.std(axis=0)

    df = pd.DataFrame(
        {
            "feature": feat_names,
            "mean_importance": mean_imp,
            "std_importance": std_imp,
            "min_importance": all_imp.min(axis=0),
            "max_importance": all_imp.max(axis=0),
            "cv": std_imp / np.clip(mean_imp, 1.0, None),
        }
    )
    return df.sort_values("mean_importance", ascending=False).reset_index(drop=True)


def looks_like_business(
    row: pd.Series,
    bus_avg_amount_q25: float,
    *,
    ref_concentration_index: float = REF_CONCENTRATION_INDEX,
    b2b_mcc: Iterable[str] = B2B_MCC,
) -> bool:
    """Behavioral B2B heuristic used for proxy-precision on unlabeled consumer cards."""
    b2b_set = b2b_mcc if isinstance(b2b_mcc, (set, frozenset)) else set(b2b_mcc)
    return bool(
        row["concentration_index"] >= 0.7 * ref_concentration_index
        and row["avg_amount"] >= bus_avg_amount_q25
        and row["weekend_share"] <= 0.20
        and str(row["dominant_mcc"]) in b2b_set
    )


def select_hidden_candidates(
    consumer_cards: pd.DataFrame,
    pu_proba: np.ndarray,
    ordinary_proba: np.ndarray,
    bus_avg_amount_q25: float,
    *,
    top_n: int = TARGET_HIDDEN_CARDS,
    ref_concentration_index: float = REF_CONCENTRATION_INDEX,
) -> tuple[pd.DataFrame, float, float]:
    """Select top-N consumer cards by PU score and compute B2B proxy-precision."""
    if consumer_cards.empty:
        raise ValueError("consumer_cards must be non-empty.")

    scored = consumer_cards.copy()
    scored[MAIN_PU_COL] = pu_proba
    scored["ordinary_proba"] = ordinary_proba

    k = min(top_n, len(scored))
    sorted_scores = scored[MAIN_PU_COL].sort_values(ascending=False)
    threshold = float(sorted_scores.iloc[k - 1])

    candidates = (
        scored[scored[MAIN_PU_COL] >= threshold]
        .sort_values(MAIN_PU_COL, ascending=False)
        .head(k)
        .copy()
    )
    candidates["plausible_business"] = candidates.apply(
        looks_like_business,
        axis=1,
        bus_avg_amount_q25=bus_avg_amount_q25,
        ref_concentration_index=ref_concentration_index,
    )
    proxy_precision = float(candidates["plausible_business"].mean())
    return candidates, threshold, proxy_precision
