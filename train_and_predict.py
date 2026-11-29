"""
Phase 2: Train Kestrel Home service-request routing model on true resolution
outcomes (final_team), validate on time-based holdout + 5-fold CV, save
model_bundle.joblib for the FastAPI service, and generate predictions.csv.
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from routing_utils import (
    CONFIDENCE_THRESHOLD,
    CURRENT_TEAMS,
    INCIDENTAL_PAY_RE,
    TEAM_RENAME_MAP,
    prepare_features_df,
)

TRANSFER_COST_RS = 305
EXTRA_CONTACT_COST_RS = 260
BOT_LICENCE_RS_YR = 320_000


def build_feature_transformer() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
                "enriched_text",
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
                "clean_text",
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                ["channel", "product_family", "warranty_status"],
            ),
            (
                "num",
                StandardScaler(),
                [
                    "text_len",
                    "word_count",
                    "has_incidental_pay",
                    "has_billing_issue",
                    "has_vague_phrase",
                ],
            ),
        ]
    )


def fit_ensemble(train_df: pd.DataFrame):
    feats = build_feature_transformer()
    X_tr = feats.fit_transform(train_df)
    y_tr = train_df["target"].values
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(X_tr, y_tr)
    svc = CalibratedClassifierCV(
        LinearSVC(C=0.25, random_state=42), cv=5
    ).fit(X_tr, y_tr)
    return feats, lr, svc


def predict_ensemble(df: pd.DataFrame, feats, lr, svc):
    X = feats.transform(df)
    probs = 0.5 * lr.predict_proba(X) + 0.5 * svc.predict_proba(X)
    idx = np.argmax(probs, axis=1)
    preds = lr.classes_[idx]
    confs = probs[np.arange(len(df)), idx]
    return preds, confs, probs


def main():
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data" if (base_dir / "data").exists() else base_dir
    train = pd.read_csv(data_dir / "train.csv")
    res = pd.read_csv(data_dir / "resolution_log.csv")
    test = pd.read_csv(data_dir / "test_unlabelled.csv")
    sample = pd.read_csv(data_dir / "sample_submission.csv")

    df = train.merge(res, on="request_id", how="left")
    df["target"] = df["final_team"].replace(TEAM_RENAME_MAP)
    df["bot_team"] = df["team_label"].replace(TEAM_RENAME_MAP)
    df["created_dt"] = pd.to_datetime(df["created_at_ist"])
    df = prepare_features_df(df)

    # 1. Time-based 3-month holdout (2026-04-01 to 2026-06-30)
    val_mask = df["created_dt"] >= "2026-04-01"
    tr = df[~val_mask].reset_index(drop=True)
    va = df[val_mask].reset_index(drop=True)

    feats_ho, lr_ho, svc_ho = fit_ensemble(tr)
    va_preds, va_confs, _ = predict_ensemble(va, feats_ho, lr_ho, svc_ho)

    ho_acc = accuracy_score(va["target"], va_preds)
    ho_f1 = f1_score(va["target"], va_preds, average="macro")
    bot_ho_acc = accuracy_score(va["target"], va["bot_team"])
    conf_mask = va_confs >= CONFIDENCE_THRESHOLD
    ho_conf_acc = accuracy_score(va.loc[conf_mask, "target"], va_preds[conf_mask])
    ho_conf_cov = conf_mask.mean()

    print("=" * 72)
    print("TIME-BASED HOLDOUT (2026-04-01 to 2026-06-30, n=2135)")
    print("=" * 72)
    print(f"Old Bot Accuracy        : {bot_ho_acc:.4f}")
    print(f"Model Overall Accuracy  : {ho_acc:.4f} (+{(ho_acc - bot_ho_acc)*100:.2f} pp)")
    print(f"Model Macro-F1          : {ho_f1:.4f}")
    print(
        f"Confident (>= {CONFIDENCE_THRESHOLD:.2f})     : "
        f"coverage={ho_conf_cov:.4f} ({conf_mask.sum()}/{len(va)}), acc={ho_conf_acc:.4f}"
    )
    low_mask = ~conf_mask
    print(
        f"Low-Conf (< {CONFIDENCE_THRESHOLD:.2f})       : "
        f"share={low_mask.mean():.4f} ({low_mask.sum()}/{len(va)}), "
        f"acc_if_forced={accuracy_score(va.loc[low_mask, 'target'], va_preds[low_mask]):.4f}"
    )

    # Incidental payment check on holdout
    inc_mask = va["clean_text"].str.contains(INCIDENTAL_PAY_RE, regex=True)
    print(
        f"Incidental payment rows (n={inc_mask.sum()}): "
        f"old_bot_acc={accuracy_score(va.loc[inc_mask, 'target'], va.loc[inc_mask, 'bot_team']):.4f} -> "
        f"model_acc={accuracy_score(va.loc[inc_mask, 'target'], va_preds[inc_mask]):.4f}"
    )

    print("\nHoldout Classification Report:")
    print(classification_report(va["target"], va_preds, labels=CURRENT_TEAMS, digits=4))

    cm = confusion_matrix(va["target"], va_preds, labels=CURRENT_TEAMS)
    cm_df = pd.DataFrame(cm, index=CURRENT_TEAMS, columns=CURRENT_TEAMS)
    print("Holdout Confusion Matrix (rows=true, cols=pred):")
    print(cm_df.to_string())

    # 2. 5-fold StratifiedKFold CV across all 10,822 rows
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.empty(len(df), dtype=object)
    oof_confs = np.zeros(len(df), dtype=float)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(df, df["target"]), 1):
        f_tr = df.iloc[tr_idx].reset_index(drop=True)
        f_va = df.iloc[va_idx].reset_index(drop=True)
        f_feats, f_lr, f_svc = fit_ensemble(f_tr)
        p, c, _ = predict_ensemble(f_va, f_feats, f_lr, f_svc)
        oof_preds[va_idx] = p
        oof_confs[va_idx] = c

    cv_acc = accuracy_score(df["target"], oof_preds)
    cv_f1 = f1_score(df["target"], oof_preds, average="macro")
    cv_conf_mask = oof_confs >= CONFIDENCE_THRESHOLD
    cv_conf_acc = accuracy_score(df.loc[cv_conf_mask, "target"], oof_preds[cv_conf_mask])
    print("\n" + "=" * 72)
    print("5-FOLD STRATIFIED CV (all 10,822 rows)")
    print("=" * 72)
    print(f"Old Bot Accuracy        : {accuracy_score(df['target'], df['bot_team']):.4f}")
    print(f"5-Fold OOF Accuracy     : {cv_acc:.4f}")
    print(f"5-Fold OOF Macro-F1     : {cv_f1:.4f}")
    print(
        f"5-Fold Confident (>= {CONFIDENCE_THRESHOLD:.2f}): "
        f"coverage={cv_conf_mask.mean():.4f} ({cv_conf_mask.sum()}/{len(df)}), acc={cv_conf_acc:.4f}"
    )

    # 3. Fit final model on all 10,822 rows & save bundle
    print("\nFitting final model on all 10,822 rows...")
    final_feats, final_lr, final_svc = fit_ensemble(df)
    bundle = {
        "feats": final_feats,
        "lr": final_lr,
        "svc": final_svc,
        "classes": list(final_lr.classes_),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "metrics": {
            "holdout_acc": float(ho_acc),
            "holdout_macro_f1": float(ho_f1),
            "holdout_conf_acc": float(ho_conf_acc),
            "holdout_conf_cov": float(ho_conf_cov),
            "cv_acc": float(cv_acc),
            "cv_macro_f1": float(cv_f1),
            "cv_conf_acc": float(cv_conf_acc),
            "cv_conf_cov": float(cv_conf_mask.mean()),
        },
    }
    joblib.dump(bundle, "model_bundle.joblib", compress=3)
    print("Saved model_bundle.joblib")

    # 4. Generate predictions.csv for test_unlabelled.csv
    test_prep = prepare_features_df(test)
    test_preds, test_confs, _ = predict_ensemble(
        test_prep, final_feats, final_lr, final_svc
    )

    sub = pd.DataFrame({"request_id": test["request_id"], "team": test_preds})
    assert list(sub.columns) == list(sample.columns), "Column mismatch!"
    assert len(sub) == len(sample) == 2178, "Row count mismatch!"
    assert (sub["request_id"].values == sample["request_id"].values).all(), "ID order mismatch!"
    assert sub["team"].isin(CURRENT_TEAMS).all(), "Invalid team name!"
    assert sub.isna().sum().sum() == 0, "Nulls found!"

    sub.to_csv("predictions.csv", index=False)
    print("\nGenerated & validated predictions.csv (2,178 rows).")
    print("Test predicted team distribution:")
    dist = pd.DataFrame(
        {
            "count": sub["team"].value_counts(),
            "pct": (sub["team"].value_counts(normalize=True) * 100).round(2),
        }
    )
    print(dist.to_string())
    print(
        f"Test low-confidence (< {CONFIDENCE_THRESHOLD:.2f}) rows: "
        f"{(test_confs < CONFIDENCE_THRESHOLD).sum()}/{len(sub)} "
        f"({(test_confs < CONFIDENCE_THRESHOLD).mean()*100:.2f}%)"
    )


if __name__ == "__main__":
    main()

