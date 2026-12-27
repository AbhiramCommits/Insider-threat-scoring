"""Evaluate the pipeline on the CERT r4.2 insider-threat benchmark.

    python evaluate_cert.py --data path/to/r4.2 --answers path/to/answers/insiders.csv

Get r4.2.tar.bz2 (4.8 GB) and answers.tar.bz2 from
https://doi.org/10.1184/R1/12841247. Only logon.csv, device.csv, email.csv and
file.csv are used, so the 14 GB http.csv can be skipped when unpacking.

The logs become the same daily table as the synthetic data, then go through the
same features and models. CERT r4.2 has no failed logins and no VPN use, so those
features are constant and are dropped. Every user is scored by models that never
saw that user.

All insiders leave the company, so the length of a user's history gives them away.
The second setting therefore keeps only the last 60 active days of every user.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.feature_engineering import aggregate_user_features

ORGANISATION = "@dtaa.com"
SEED = 42
REPEATS = 5
REVIEW = 70
LAST_DAYS = 60


def read(path, columns):
    frame = pd.read_csv(path, usecols=["user", "date", *columns])
    frame["when"] = pd.to_datetime(frame.pop("date"), format="%m/%d/%Y %H:%M:%S")
    frame["date"] = frame["when"].dt.normalize()
    return frame


def daily_table(folder):
    keys = ["user", "date"]
    logon = read(folder / "logon.csv", ["activity"]).query("activity == 'Logon'")
    hour = logon["when"].dt.hour
    logon = logon.assign(hour=hour, after=((hour < 7) | (hour > 19)).astype(int))
    days = logon.groupby(keys).agg(login_hour=("hour", "min"), after_hours_login=("after", "max"))

    usb = read(folder / "device.csv", ["activity"]).query("activity == 'Connect'")
    days["usb_events"] = usb.groupby(keys).size()
    days["file_access_count"] = read(folder / "file.csv", []).groupby(keys).size()

    parts = []
    for chunk in pd.read_csv(folder / "email.csv", usecols=["user", "date", "to", "cc", "bcc"], chunksize=500_000):
        people = chunk[["to", "cc", "bcc"]].fillna("").agg(";".join, axis=1)
        chunk["recipients"] = people.str.count("@")
        chunk["external"] = chunk["recipients"] - people.str.count(ORGANISATION)
        chunk["date"] = pd.to_datetime(chunk["date"].str[:10], format="%m/%d/%Y")
        parts.append(chunk.groupby(keys).agg(n=("to", "size"), r=("recipients", "sum"), e=("external", "sum")))
    email = pd.concat(parts).groupby(level=[0, 1]).sum()
    days["email_sent_count"] = email["n"]
    days["email_external_ratio"] = email["e"] / email["r"]

    days = days.fillna(0).reset_index().rename(columns={"user": "user_id"})
    days["is_weekend"] = (days["date"].dt.day_of_week >= 5).astype(int)
    days["failed_logins"] = 0
    days["vpn_usage"] = 0
    return days


def models():
    return {
        "Logistic Regression": Pipeline(
            [
                ("scale", StandardScaler()),
                ("smote", SMOTE(random_state=SEED)),
                ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("smote", SMOTE(random_state=SEED)),
                ("clf", RandomForestClassifier(200, class_weight="balanced", n_jobs=4, random_state=SEED)),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("smote", SMOTE(random_state=SEED)),
                ("clf", XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, n_jobs=4, random_state=SEED)),
            ]
        ),
    }


def evaluate(model, x, y, scenario, left):
    runs = []
    for repeat in range(REPEATS):
        p = np.zeros(len(y))
        for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED + repeat).split(x, y):
            p[test] = model.fit(x.iloc[train], y[train]).predict_proba(x.iloc[test])[:, 1]
        flagged = p >= 0.5
        top = np.argsort(-p)[:REVIEW]
        run = {
            "precision": precision_score(y, flagged),
            "recall": recall_score(y, flagged),
            "f1": f1_score(y, flagged),
            "roc_auc": roc_auc_score(y, p),
            "average_precision": average_precision_score(y, p),
            f"insiders_in_top_{REVIEW}": int(y[top].sum()),
            "roc_auc_among_leavers": roc_auc_score(y[left], p[left]),
        }
        for number in (1, 2, 3):
            run[f"recall_scenario_{number}"] = flagged[scenario == number].mean()
        runs.append(run)
    runs = pd.DataFrame(runs)
    return {k: {"mean": round(runs[k].mean(), 3), "sd": round(runs[k].std(), 3)} for k in runs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/cert_r42_metrics.json"))
    args = parser.parse_args()

    days = daily_table(args.data).sort_values(["user_id", "date"])
    answers = pd.read_csv(args.answers)
    answers = answers[answers["dataset"].astype(str) == "4.2"].set_index("user")["scenario"].astype(int)
    last_seen = days.groupby("user_id")["date"].max()
    leavers = last_seen[last_seen < days["date"].max() - pd.Timedelta(days=14)].index

    results = {"users": days["user_id"].nunique(), "insiders": len(answers), "user_days": len(days)}
    results["insiders_per_scenario"] = {str(n): int((answers == n).sum()) for n in (1, 2, 3)}
    results["users_who_left"] = len(leavers)
    results["insiders_who_left"] = int(answers.index.isin(leavers).sum())
    print(results)

    settings = {"full_history": days, f"last_{LAST_DAYS}_active_days": days.groupby("user_id").tail(LAST_DAYS)}
    for setting, table in settings.items():
        features = aggregate_user_features(table).fillna(0)
        scenario = features["user_id"].map(answers).fillna(0).to_numpy(int)
        y = (scenario > 0).astype(int)
        left = features["user_id"].isin(leavers).to_numpy()
        x = features.drop(columns="user_id")
        x = x.loc[:, x.nunique() > 1]
        results[setting] = {"features": x.shape[1]}
        results[setting]["roc_auc_fewest_active_days"] = round(roc_auc_score(y, -features["days_active"]), 3)
        for name, model in models().items():
            results[setting][name] = evaluate(model, x, y, scenario, left)
            print(setting, name, {k: float(v["mean"]) for k, v in results[setting][name].items()}, flush=True)
    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
