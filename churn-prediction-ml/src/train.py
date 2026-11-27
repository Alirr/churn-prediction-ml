"""Train, compare and evaluate churn models, then tune the decision threshold
on business cost instead of the default 0.5.

Usage:
    python src/generate_data.py
    python src/train.py
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "churn.csv"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
SEED = 42

# Business assumptions used to choose the threshold (edit to match your case)
OFFER_COST = 20.0        # cost of contacting a customer with a retention offer
OFFER_SUCCESS = 0.30     # share of at-risk customers the offer actually saves
CUSTOMER_VALUE = 300.0   # value kept when a churner is saved

CATEGORICAL = [
    "contract", "internet_service", "tech_support", "online_security",
    "streaming_services", "payment_method", "paperless_billing", "partner", "dependents",
]
NUMERIC = [
    "tenure_months", "senior_citizen", "support_tickets_90d", "monthly_charges", "total_charges",
]


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])


def candidate_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=SEED
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=250, max_depth=4, l2_regularization=1.0, random_state=SEED
        ),
    }


def profit_at(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> float:
    """Expected net value per 1,000 customers of contacting everyone scoring >= threshold."""
    contacted = proba >= threshold
    saved = (contacted & (y_true == 1)).sum() * OFFER_SUCCESS * CUSTOMER_VALUE
    return float((saved - contacted.sum() * OFFER_COST) / len(y_true) * 1000)


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    X = df[CATEGORICAL + NUMERIC]
    y = (df["churn"] == "Yes").astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    # ---- 1. Compare models with cross-validation on the training set only ------------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in candidate_models().items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
        )
        rows.append({
            "model": name,
            "cv_roc_auc": scores["test_roc_auc"].mean(),
            "cv_roc_auc_std": scores["test_roc_auc"].std(),
            "cv_pr_auc": scores["test_pr_auc"].mean(),
        })
        print(f"{name:<22} ROC-AUC {rows[-1]['cv_roc_auc']:.3f} (+/- {rows[-1]['cv_roc_auc_std']:.3f})")
    comparison = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False)
    comparison.to_csv(REPORTS / "model_comparison.csv", index=False)

    # ---- 2. Fit the winner and evaluate once on the untouched test set -----------------
    best_name = comparison.iloc[0]["model"]
    best = Pipeline([("prep", build_preprocessor()), ("model", candidate_models()[best_name])])
    best.fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]

    # ---- 3. Choose the threshold that maximises expected profit ------------------------
    # The threshold is tuned on out-of-fold predictions from the TRAINING set, so the
    # test set stays untouched and the reported profit is an honest estimate.
    oof = cross_val_predict(
        Pipeline([("prep", build_preprocessor()), ("model", candidate_models()[best_name])]),
        X_train, y_train, cv=cv, method="predict_proba",
    )[:, 1]
    thresholds = np.linspace(0.05, 0.95, 91)
    profits = np.array([profit_at(y_train, oof, t) for t in thresholds])
    best_t = float(thresholds[profits.argmax()])
    pred = (proba >= best_t).astype(int)

    metrics = {
        "selected_model": best_name,
        "test_roc_auc": roc_auc_score(y_test, proba),
        "test_pr_auc": average_precision_score(y_test, proba),
        "baseline_churn_rate": float(y_test.mean()),
        "chosen_threshold": best_t,
        "precision_at_threshold": precision_score(y_test, pred),
        "recall_at_threshold": recall_score(y_test, pred),
        "f1_at_threshold": f1_score(y_test, pred),
        "test_profit_per_1000_at_threshold": profit_at(y_test, proba, best_t),
        "test_profit_per_1000_contact_everyone": profit_at(y_test, proba, 0.0),
        "business_assumptions": {
            "offer_cost": OFFER_COST, "offer_success_rate": OFFER_SUCCESS,
            "customer_value": CUSTOMER_VALUE,
        },
    }

    # ---- 4. Error analysis: where does the model miss churners? -----------------------
    test_df = X_test.copy()
    test_df["y"], test_df["pred"], test_df["proba"] = y_test, pred, proba
    seg = (
        test_df[test_df["y"] == 1]
        .groupby("contract")
        .agg(churners=("y", "size"), caught=("pred", "sum"))
    )
    seg["recall"] = seg["caught"] / seg["churners"]
    seg.round(3).to_csv(REPORTS / "recall_by_contract.csv")

    test_df["decile"] = pd.qcut(test_df["proba"].rank(method="first"), 10, labels=False) + 1
    lift = test_df.groupby("decile").agg(customers=("y", "size"), churn_rate=("y", "mean"))
    lift["lift_vs_avg"] = lift["churn_rate"] / y_test.mean()
    lift.sort_index(ascending=False).round(3).to_csv(REPORTS / "lift_by_decile.csv")

    # ---- 5. Explainability: permutation importance on the test set ---------------------
    imp = permutation_importance(
        best, X_test, y_test, scoring="roc_auc", n_repeats=8, random_state=SEED, n_jobs=-1
    )
    importance = (
        pd.Series(imp.importances_mean, index=X_test.columns).sort_values(ascending=True)
    )
    importance.sort_values(ascending=False).round(4).to_csv(REPORTS / "feature_importance.csv")

    # ---- 6. Figures ----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, proba, ax=ax, name=best_name)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("ROC curve (test set)")
    fig.tight_layout(); fig.savefig(FIGS / "roc_curve.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_test, proba, ax=ax, name=best_name)
    ax.axhline(y_test.mean(), color="k", ls="--", alpha=0.4, label="Baseline")
    ax.legend(); ax.set_title("Precision-recall curve (test set)")
    fig.tight_layout(); fig.savefig(FIGS / "pr_curve.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix @ threshold {best_t:.2f}")
    fig.tight_layout(); fig.savefig(FIGS / "confusion_matrix.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(thresholds, profits, color="#1f77b4")
    ax.axvline(best_t, color="crimson", ls="--", label=f"Best threshold = {best_t:.2f}")
    ax.set_xlabel("Decision threshold"); ax.set_ylabel("Expected net value per 1,000 customers ($)")
    ax.set_title("Profit curve (out-of-fold, training set)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIGS / "profit_curve.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    importance.plot.barh(ax=ax, color="#2a9d8f")
    ax.set_xlabel("Drop in ROC-AUC when feature is shuffled")
    ax.set_title("Permutation importance (test set)")
    fig.tight_layout(); fig.savefig(FIGS / "feature_importance.png", dpi=150); plt.close(fig)

    # ---- 7. Save artefacts ---------------------------------------------------------------
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump({"pipeline": best, "threshold": best_t}, ROOT / "churn_model.joblib")

    print("\n=== Test-set results ===")
    for k in ["selected_model", "test_roc_auc", "test_pr_auc", "chosen_threshold",
              "precision_at_threshold", "recall_at_threshold",
              "test_profit_per_1000_at_threshold", "test_profit_per_1000_contact_everyone"]:
        v = metrics[k]
        print(f"{k:<34} {v:.3f}" if isinstance(v, float) else f"{k:<34} {v}")
    print("\nRecall by contract type:\n", seg.round(3))
    print("\nTop drivers:\n", importance.sort_values(ascending=False).head(6).round(4))


if __name__ == "__main__":
    main()
