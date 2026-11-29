"""Phase 1: Exploratory Data Analysis & Data Audit for Kestrel Home Service-Request Routing."""

from __future__ import annotations

import re
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" if (BASE_DIR / "data").exists() else BASE_DIR

TEAM_RENAME_MAP = {
    "Installations": "Installs & Demo",
    "Consumables": "Filters & Consumables",
}

CURRENT_TEAMS = [
    "Installs & Demo",
    "Repairs",
    "Filters & Consumables",
    "Billing",
    "Returns & Replacement",
    "Warranty Claims",
    "Product Advice",
]


def normalize_team(series: pd.Series) -> pd.Series:
    return series.replace(TEAM_RENAME_MAP)


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test_unlabelled.csv")
    res = pd.read_csv(DATA_DIR / "resolution_log.csv")
    teams = pd.read_csv(DATA_DIR / "teams.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

    print("=" * 72)
    print("1. DATASET SHAPES & MISSING VALUES")
    print("=" * 72)
    for name, df in [
        ("train", train),
        ("test_unlabelled", test),
        ("resolution_log", res),
        ("teams", teams),
        ("sample_submission", sample_sub),
    ]:
        print(f"{name:18s}: shape={df.shape}, nulls={df.isna().sum().to_dict()}")

    print(f"\ntrain request_id == resolution_log request_id: {(train['request_id'] == res['request_id']).all()}")
    print(f"test request_id == sample_submission request_id: {(test['request_id'] == sample_sub['request_id']).all()}")

    # Merge train + resolution_log
    df = train.merge(res, on="request_id", how="inner")
    df["created_dt"] = pd.to_datetime(df["created_at_ist"])
    df["resolved_dt_raw"] = pd.to_datetime(df["resolved_at"])

    # Normalize team names
    df["bot_team"] = normalize_team(df["team_label"])
    df["first_team_norm"] = normalize_team(df["first_team"])
    df["final_team_norm"] = normalize_team(df["final_team"])

    print("\n" + "=" * 72)
    print("2. DATE RANGES & SOURCE BREAKDOWN")
    print("=" * 72)
    test["created_dt"] = pd.to_datetime(test["created_at_ist"])
    print(f"Train created_at_ist : {df['created_dt'].min()} -> {df['created_dt'].max()}")
    print(f"Test  created_at_ist : {test['created_dt'].min()} -> {test['created_dt'].max()}")
    print("\nTrain source counts:")
    print(df["source"].value_counts().to_string())
    print("\nTest source counts:")
    print(test["source"].value_counts().to_string())

    # Check Zoho UTC vs IST timestamp bug
    df["raw_diff_hours"] = (df["resolved_dt_raw"] - df["created_dt"]).dt.total_seconds() / 3600.0
    print("\nRaw resolution time (hours) by source (before UTC->IST fix):")
    print(df.groupby("source")["raw_diff_hours"].describe().round(2).to_string())
    neg_by_source = df.groupby("source")["raw_diff_hours"].apply(lambda s: (s < 0).sum())
    print(f"Negative resolution durations by source (raw): {neg_by_source.to_dict()}")

    # Apply +5h30m UTC->IST fix for legacy_zoho resolved_at
    df["resolved_dt_ist"] = df["resolved_dt_raw"]
    zoho_mask = df["source"] == "legacy_zoho"
    df.loc[zoho_mask, "resolved_dt_ist"] = df.loc[zoho_mask, "resolved_dt_raw"] + pd.Timedelta(hours=5, minutes=30)
    df["fixed_diff_hours"] = (df["resolved_dt_ist"] - df["created_dt"]).dt.total_seconds() / 3600.0
    neg_fixed = df.groupby("source")["fixed_diff_hours"].apply(lambda s: (s < 0).sum())
    print(f"Negative resolution durations by source (after UTC->IST fix): {neg_fixed.to_dict()}")

    # Check non-ASCII / encoding artifacts in request_text
    non_ascii = df[df["request_text"].str.contains(r"[^\x00-\x7F]", regex=True, na=False)]
    print(f"\nRows with non-ASCII chars in train: {len(non_ascii)} ({len(non_ascii)/len(df):.2%})")
    print("By source:", non_ascii["source"].value_counts().to_dict())
    if len(non_ascii) > 0:
        print("Sample non-ASCII texts:")
        for txt in non_ascii["request_text"].head(5):
            print("  -", repr(txt))
    non_ascii_test = test[test["request_text"].str.contains(r"[^\x00-\x7F]", regex=True, na=False)]
    print(f"Rows with non-ASCII chars in test : {len(non_ascii_test)}")

    print("\n" + "=" * 72)
    print("3. OLD BOT PERFORMANCE (team_label vs final_team) & COST ANALYSIS")
    print("=" * 72)
    bot_match_first = (df["bot_team"] == df["first_team_norm"]).mean()
    bot_match_final = (df["bot_team"] == df["final_team_norm"]).mean()
    misrouted = df["bot_team"] != df["final_team_norm"]
    n_misrouted = int(misrouted.sum())
    total_transfers = int(df["transfers"].sum())
    n_with_transfers = int((df["transfers"] > 0).sum())

    print(f"Total train requests          : {len(df)}")
    print(f"team_label == first_team      : {bot_match_first:.4%}")
    print(f"Old bot accuracy (vs final)   : {bot_match_final:.4%} ({len(df) - n_misrouted}/{len(df)})")
    print(f"Misrouted requests            : {n_misrouted} ({n_misrouted/len(df):.2%})")
    print(f"Requests with transfers > 0   : {n_with_transfers} ({n_with_transfers/len(df):.2%})")
    print(f"Total transfers               : {total_transfers} (avg {total_transfers/len(df):.3f}/ticket)")

    # Cost calculation per ops-policy.pdf §4:
    # Rs 305 per transfer + Rs 260 extra customer contact per misrouted request
    transfer_cost = total_transfers * 305
    extra_contact_cost = n_misrouted * 260
    total_misroute_cost = transfer_cost + extra_contact_cost
    months = (df["created_dt"].max() - df["created_dt"].min()).days / 30.4375
    annual_factor = 12.0 / months
    print(f"Span (months)                 : {months:.2f}")
    print(f"15-month transfer cost        : Rs {transfer_cost:,.0f}")
    print(f"15-month extra contact cost   : Rs {extra_contact_cost:,.0f}")
    print(f"Total misroute cost (train)   : Rs {total_misroute_cost:,.0f}")
    print(f"Annualised misroute cost      : Rs {total_misroute_cost * annual_factor:,.0f}/year")
    print(f"Plus vendor bot licence       : Rs 320,000/year")
    print(f"Total annualised cost         : Rs {total_misroute_cost * annual_factor + 320000:,.0f}/year")

    print("\nOld Bot Accuracy by Month (last 6 months):")
    df["ym"] = df["created_dt"].dt.to_period("M")
    monthly = df.groupby("ym").agg(
        total=("request_id", "count"),
        bot_acc=("final_team_norm", lambda s: (df.loc[s.index, "bot_team"] == s).mean()),
        avg_transfers=("transfers", "mean"),
    )
    print(monthly.tail(8).round(4).to_string())

    print("\nConfusion: bot_team (rows) vs final_team_norm (cols):")
    ct = pd.crosstab(df["bot_team"], df["final_team_norm"], margins=True)
    print(ct.to_string())

    print("\nPer-team bot precision (when bot sends to X, how often is X final_team?):")
    for t in CURRENT_TEAMS:
        sub = df[df["bot_team"] == t]
        prec = (sub["final_team_norm"] == t).mean() if len(sub) else 0.0
        rec_sub = df[df["final_team_norm"] == t]
        rec = (rec_sub["bot_team"] == t).mean() if len(rec_sub) else 0.0
        print(f"  {t:22s}: bot_sent={len(sub):4d}, true_final={len(rec_sub):4d}, prec={prec:.2%}, rec={rec:.2%}")

    print("\n" + "=" * 72)
    print("4. TRUE TEAM WORKLOAD (For Ritu's Headcount Planning)")
    print("=" * 72)
    workload = df["final_team_norm"].value_counts().to_frame("true_count")
    workload["true_share"] = (workload["true_count"] / len(df) * 100).round(2)
    workload["bot_assigned"] = df["bot_team"].value_counts()
    workload["diff"] = workload["true_count"] - workload["bot_assigned"]
    print(workload.to_string())

    print("\n" + "=" * 72)
    print("5. FEATURE DISTRIBUTIONS & EDGE CASES")
    print("=" * 72)
    print("Channel distribution (train vs test):")
    print(pd.DataFrame({"train%": train["channel"].value_counts(normalize=True)*100,
                        "test%": test["channel"].value_counts(normalize=True)*100}).round(2).to_string())
    print("\nProduct family distribution (train vs test):")
    print(pd.DataFrame({"train%": train["product_family"].value_counts(normalize=True)*100,
                        "test%": test["product_family"].value_counts(normalize=True)*100}).round(2).to_string())
    print("\nWarranty status distribution (train vs test):")
    print(pd.DataFrame({"train%": train["warranty_status"].value_counts(normalize=True)*100,
                        "test%": test["warranty_status"].value_counts(normalize=True)*100}).round(2).to_string())

    # Incidental payment phrases
    incidental_pat = r"\b(paid via card|paid on upi|paid by emi|i paid extra|already paid in full|payment done)\b"
    inc = df[df["request_text"].str.contains(incidental_pat, case=False, regex=True, na=False)]
    print(f"\nIncidental payment phrase rows in train: {len(inc)}")
    print("  Bot sent to Billing:", (inc["bot_team"] == "Billing").mean().round(4))
    print("  True final_team distribution for incidental payment rows:")
    print(inc["final_team_norm"].value_counts().to_string())

    # Ambiguous / vague phrases
    vague_pat = r"\b(please call back regarding|someone contact me about|not happy with|complaint about|sir help|pls help - help)\b"
    vague = df[df["request_text"].str.contains(vague_pat, case=False, regex=True, na=False)]
    print(f"\nVague/callback-style rows in train: {len(vague)} ({len(vague)/len(df):.2%})")
    print("  True final_team distribution for vague rows:")
    print(vague["final_team_norm"].value_counts().to_string())

    # Check if there are short/single-clause vs multi-clause (comma-separated intents)
    # Also check bot accuracy on legacy_zoho vs crm
    print("\nOld bot accuracy by source:")
    print(df.groupby("source").apply(lambda g: (g["bot_team"] == g["final_team_norm"]).mean()).round(4).to_string())


if __name__ == "__main__":
    main()

