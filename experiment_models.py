"""
Phase 2a: Model selection & feature engineering experiments.
Uses a strict time-based holdout (last 3 months: 2026-04-01 to 2026-06-30,
matching the 3-month test window) plus 5-fold CV.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict

TEAM_RENAME_MAP = {
    "Installations": "Installs & Demo",
    "Consumables": "Filters & Consumables",
}

MOJIBAKE_MAP = {
    "â€¦": "...",
    "â€™": "'",
    "â€˜": "'",
    "â€œ": '"',
    "â€\x9d": '"',
    "â€“": "-",
    "â€”": "-",
    "é": "e",
    "è": "e",
    "á": "a",
}


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    for bad, good in MOJIBAKE_MAP.items():
        text = text.replace(bad, good)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"\s+", " ", text).strip()
    return text


INCIDENTAL_PAY_RE = re.compile(
    r"\b(paid by|paid via|paid on|already paid|payment done|i paid extra)\b", re.I
)
BILLING_ISSUE_RE = re.compile(
    r"\b(invoice|gst|double charge|charged twice|billing|receipt|emi conversion|overcharged|wrong amount|txn|transaction failed|deducted twice)\b",
    re.I,
)
VAGUE_RE = re.compile(
    r"^(pls |please )?(call back|call me|sir help|madam help|need help|urgent help|kindly call|contact me)",
    re.I,
)


def prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["clean_text"] = out["request_text"].apply(clean_text)
    out["text_len"] = out["clean_text"].str.len()
    out["word_count"] = out["clean_text"].str.split().str.len()
    out["has_incidental_pay"] = out["clean_text"].str.contains(INCIDENTAL_PAY_RE).astype(int)
    out["has_billing_issue"] = out["clean_text"].str.contains(BILLING_ISSUE_RE).astype(int)
    out["is_vague_prefix"] = out["clean_text"].str.contains(VAGUE_RE).astype(int)
    # Combined text with structured tokens so TF-IDF can also see warranty/product interactions
    out["enriched_text"] = (
        out["clean_text"]
        + " __prod_" + out["product_family"].str.lower().str.replace(" ", "_")
        + " __war_" + out["warranty_status"].str.lower()
        + " __chan_" + out["channel"].str.lower()
    )
    return out


def build_features(use_enriched: bool = True) -> ColumnTransformer:
    text_col = "enriched_text" if use_enriched else "clean_text"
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
                text_col,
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
                ["text_len", "word_count", "has_incidental_pay", "has_billing_issue", "is_vague_prefix"],
            ),
        ]
    )


def main():
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data" if (base_dir / "data").exists() else base_dir
    train = pd.read_csv(data_dir / "train.csv")
    res = pd.read_csv(data_dir / "resolution_log.csv")
    df = train.merge(res, on="request_id", how="left")
    df["target"] = df["final_team"].replace(TEAM_RENAME_MAP)
    df["bot_team"] = df["team_label"].replace(TEAM_RENAME_MAP)
    df["created_dt"] = pd.to_datetime(df["created_at_ist"])
    df = prepare_df(df)

    # Time-based holdout: last 3 months (2026-04-01 onwards)
    val_mask = df["created_dt"] >= "2026-04-01"
    tr = df[~val_mask].reset_index(drop=True)
    va = df[val_mask].reset_index(drop=True)
    print(f"Time split: train={len(tr)}, val={len(va)}")
    print(f"Old bot accuracy on val: {accuracy_score(va['target'], va['bot_team']):.4f}")

    candidates = {
        "LogReg_C2": LogisticRegression(C=2.0, max_iter=1000, random_state=42),
        "LogReg_C4": LogisticRegression(C=4.0, max_iter=1000, random_state=42),
        "LogReg_C1": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        "LinearSVC_C0.5": LinearSVC(C=0.5, random_state=42),
        "LinearSVC_C0.2": LinearSVC(C=0.2, random_state=42),
        "Ridge_a1.0": RidgeClassifier(alpha=1.0, random_state=42),
        "Ridge_a2.0": RidgeClassifier(alpha=2.0, random_state=42),
    }

    for name, clf in candidates.items():
        pipe = Pipeline([("feats", build_features(True)), ("clf", clf)])
        pipe.fit(tr, tr["target"])
        preds = pipe.predict(va)
        acc = accuracy_score(va["target"], preds)
        f1 = f1_score(va["target"], preds, average="macro")
        non_vague = va["is_vague_prefix"] == 0
        nv_acc = accuracy_score(va.loc[non_vague, "target"], preds[non_vague])
        print(f"{name:18s} | val_acc={acc:.4f} | non_vague_acc={nv_acc:.4f} | val_macro_f1={f1:.4f}")

    # Test Calibrated LinearSVC + LogReg soft-voting blend
    feats = build_features(True)
    X_tr = feats.fit_transform(tr)
    X_va = feats.transform(va)
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(X_tr, tr["target"])
    svc = CalibratedClassifierCV(LinearSVC(C=0.2, random_state=42), cv=5).fit(X_tr, tr["target"])
    p_lr = lr.predict_proba(X_va)
    p_svc = svc.predict_proba(X_va)
    for w_lr in [0.0, 0.3, 0.5, 0.7, 1.0]:
        p_blend = w_lr * p_lr + (1 - w_lr) * p_svc
        preds = lr.classes_[np.argmax(p_blend, axis=1)]
        confs = np.max(p_blend, axis=1)
        acc = accuracy_score(va["target"], preds)
        f1 = f1_score(va["target"], preds, average="macro")
        print(f"Blend(w_lr={w_lr:.1f})   | val_acc={acc:.4f} | val_macro_f1={f1:.4f}")

    # Inspect sample errors on non-vague rows for Blend(0.5)
    p_blend = 0.5 * p_lr + 0.5 * p_svc
    preds = lr.classes_[np.argmax(p_blend, axis=1)]
    confs = np.max(p_blend, axis=1)
    va_err = va.copy()
    va_err["pred"] = preds
    va_err["conf"] = confs
    for thresh in [0.4, 0.5, 0.6, 0.7]:
        cov = (confs >= thresh).mean()
        acc_cov = accuracy_score(va_err.loc[confs >= thresh, "target"], va_err.loc[confs >= thresh, "pred"])
        print(f"Conf >= {thresh:.1f}: coverage={cov:.4f} ({(confs>=thresh).sum()}/{len(va_err)}), acc={acc_cov:.4f}")

    wrong = va_err[(va_err["pred"] != va_err["target"]) & (va_err["is_vague_prefix"] == 0)]
    print(f"\nNon-vague errors: {len(wrong)} / {(va_err['is_vague_prefix']==0).sum()}")
    print("Top confusion pairs (true -> pred):")
    print(wrong.groupby(["target", "pred"]).size().sort_values(ascending=False).head(10).to_string())
    print("\nSample 15 non-vague errors:")
    for _, r in wrong.head(15).iterrows():
        print(f"  [{r['warranty_status']}|{r['product_family']}] true={r['target']} pred={r['pred']} ({r['conf']:.2f}) | {r['clean_text']}")


if __name__ == "__main__":
    main()

