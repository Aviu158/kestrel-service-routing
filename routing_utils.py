"""
Shared preprocessing, feature engineering, and human-readable explanation
helpers for Kestrel Home service-request routing.
"""
import re
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

CURRENT_TEAMS = [
    "Installs & Demo",
    "Repairs",
    "Filters & Consumables",
    "Billing",
    "Returns & Replacement",
    "Warranty Claims",
    "Product Advice",
]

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

INCIDENTAL_PAY_RE = re.compile(
    r"\b(?:paid by|paid via|paid on|already paid|payment done|i paid extra)\b",
    re.I,
)
BILLING_ISSUE_RE = re.compile(
    r"\b(?:invoice|gst|double charge|charged twice|billing|receipt|emi conversion|overcharged|wrong amount|txn|transaction failed|deducted twice)\b",
    re.I,
)
VAGUE_RE = re.compile(
    r"\b(?:call back|call me|sir help|madam help|need help|someone contact me|kindly call|contact me)\b",
    re.I,
)

CLARIFYING_PROMPT = (
    "Low routing confidence — ask the customer one clarifying question before "
    "assigning a team (e.g., 'Are you looking for installation/demo, a repair, "
    "replacement/return, warranty claim, filter/part order, or a billing/invoice fix?')."
)

CONFIDENCE_THRESHOLD = 0.50

EXPLAIN_STOPWORDS = {
    "a", "an", "the", "my", "our", "your", "this", "that", "it", "is", "was",
    "are", "be", "to", "of", "in", "on", "for", "from", "with", "about", "and",
    "or", "not", "please", "pls", "kindly", "sir", "madam", "hi", "hello",
    "namaste", "thanks", "thank", "you", "team", "good", "morning", "evening",
    "need", "want", "get", "has", "have", "had", "i", "me", "we",
}


def clean_text(text: str) -> str:
    """Fix legacy Zoho mojibake/non-ASCII artifacts and normalize whitespace."""
    if not isinstance(text, str):
        return ""
    for bad, good in MOJIBAKE_MAP.items():
        text = text.replace(bad, good)
    text = text.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", text).strip()


def prepare_features_df(df: pd.DataFrame) -> pd.DataFrame:
    """Create cleaned text, policy regex flags, and enriched text columns."""
    out = df.copy()
    out["clean_text"] = out["request_text"].apply(clean_text)
    out["text_len"] = out["clean_text"].str.len().astype(float)
    out["word_count"] = out["clean_text"].str.split().str.len().astype(float)
    out["has_incidental_pay"] = (
        out["clean_text"].str.contains(INCIDENTAL_PAY_RE, regex=True).astype(float)
    )
    out["has_billing_issue"] = (
        out["clean_text"].str.contains(BILLING_ISSUE_RE, regex=True).astype(float)
    )
    out["has_vague_phrase"] = (
        out["clean_text"].str.contains(VAGUE_RE, regex=True).astype(float)
    )
    out["enriched_text"] = (
        out["clean_text"]
        + " __prod_"
        + out["product_family"].astype(str).str.lower().str.replace(" ", "_", regex=False)
        + " __war_"
        + out["warranty_status"].astype(str).str.lower()
        + " __chan_"
        + out["channel"].astype(str).str.lower()
    )
    return out


def explain_prediction(
    row_df: pd.DataFrame,
    feats,
    lr_model,
    pred_team: str,
    confidence: float,
    top_k: int = 4,
) -> List[str]:
    """
    Generate plain-English reasons a Kestrel employee can read, combining:
    - Top positive word/phrase & metadata signals from LogisticRegression
    - Policy-specific notes (incidental payment vs billing, warranty status, vague request)
    """
    reasons: List[str] = []
    clean = str(row_df["clean_text"].iloc[0])
    warranty = str(row_df["warranty_status"].iloc[0])
    product = str(row_df["product_family"].iloc[0])

    # Policy check notes
    if INCIDENTAL_PAY_RE.search(clean) and not BILLING_ISSUE_RE.search(clean):
        if pred_team != "Billing":
            reasons.append(
                "Payment mention appears incidental (not an invoice/GST/double-charge issue), "
                f"so per Ops Policy §3 it is routed to {pred_team} rather than Billing."
            )
    if BILLING_ISSUE_RE.search(clean) and pred_team == "Billing":
        reasons.append("Request mentions an explicit billing/invoice/GST/payment-error issue.")

    # Extract top contributing word n-gram features for the predicted class
    X_row = feats.transform(row_df)
    class_idx = int(np.where(lr_model.classes_ == pred_team)[0][0])
    coefs = lr_model.coef_[class_idx]
    feature_names = feats.get_feature_names_out()

    row_coo = X_row.tocoo()
    contribs: List[Tuple[float, str]] = []
    for col_idx, val in zip(row_coo.col, row_coo.data):
        score = float(val * coefs[col_idx])
        if score > 0:
            fname = str(feature_names[col_idx])
            if fname.startswith("word_tfidf__"):
                token = fname.replace("word_tfidf__", "")
                if not token.startswith("__"):
                    words = token.split()
                    if any(w not in EXPLAIN_STOPWORDS for w in words):
                        contribs.append((score, token))

    contribs.sort(key=lambda x: x[0], reverse=True)
    top_tokens = [tok for _, tok in contribs[:top_k]]
    if top_tokens:
        reasons.append(
            f"Key phrases matching '{pred_team}': " + ", ".join(f'"{t}"' for t in top_tokens) + "."
        )

    reasons.append(f"Context: {product} ({warranty.replace('_', ' ')}).")

    if confidence < CONFIDENCE_THRESHOLD:
        reasons.append(CLARIFYING_PROMPT)

    return reasons

