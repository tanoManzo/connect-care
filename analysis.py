from __future__ import annotations
import pandas as pd

METRICS = [
    "calories_in",
    "sleep_hours",
    "steps",
    "active_minutes",
    "fasting_glucose_mg_dl",
    "adherence_score",
]


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["user_id", "date"]).reset_index(drop=True)


def dataset_overview(df: pd.DataFrame) -> pd.DataFrame:
    out = {
        "rows": [len(df)],
        "users": [df["user_id"].nunique()],
        "days": [df["date"].nunique()],
        "start_date": [df["date"].min().date().isoformat()],
        "end_date": [df["date"].max().date().isoformat()],
        "avg_risk_flag_rate": [round(df["risk_flag"].mean(), 3)],
    }
    return pd.DataFrame(out)


def cohort_trends(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("date", as_index=False)[METRICS + ["risk_flag"]]
        .mean(numeric_only=True)
        .round(3)
    )


def trajectory_counts(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df[["user_id", "trajectory_label"]]
        .drop_duplicates()
        .groupby("trajectory_label", as_index=False)
        .agg(users=("user_id", "count"))
        .sort_values("users", ascending=False)
        .reset_index(drop=True)
    )


def risk_group_counts(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df[["user_id", "diabetes_risk_group"]]
        .drop_duplicates()
        .groupby("diabetes_risk_group", as_index=False)
        .agg(users=("user_id", "count"))
        .sort_values("users", ascending=False)
        .reset_index(drop=True)
    )


def latest_user_rows(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.sort_values("date")
        .groupby("user_id", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )


def high_risk_users(df: pd.DataFrame) -> pd.DataFrame:
    latest = latest_user_rows(df)
    out = latest[
        [
            "user_id",
            "trajectory_label",
            "diabetes_risk_group",
            "calories_in",
            "sleep_hours",
            "steps",
            "fasting_glucose_mg_dl",
            "adherence_score",
            "risk_flag",
        ]
    ].sort_values(
        ["risk_flag", "fasting_glucose_mg_dl", "steps"],
        ascending=[False, False, True]
    )
    return out.reset_index(drop=True)


def user_timeseries(df: pd.DataFrame, user_id: str) -> pd.DataFrame:
    cols = [
        "date",
        "user_id",
        "trajectory_label",
        "diabetes_risk_group",
        "calories_in",
        "sleep_hours",
        "steps",
        "active_minutes",
        "weight_kg",
        "fasting_glucose_mg_dl",
        "adherence_score",
        "risk_flag",
    ]
    return df.loc[df["user_id"] == user_id, cols].copy()


def user_membership(df: pd.DataFrame, user_id: str) -> pd.DataFrame:
    latest = latest_user_rows(df)
    result = latest.loc[
        latest["user_id"] == user_id,
        [
            "user_id",
            "trajectory_label",
            "diabetes_risk_group",
            "risk_flag",
            "adherence_score",
            "sleep_hours",
            "steps",
            "fasting_glucose_mg_dl",
        ],
    ].copy()
    return result.reset_index(drop=True)


def segment_trends(df: pd.DataFrame, risk_group: str, trajectory: str) -> pd.DataFrame:
    dff = df.copy()
    if risk_group != "All":
        dff = dff[dff["diabetes_risk_group"] == risk_group]
    if trajectory != "All":
        dff = dff[dff["trajectory_label"] == trajectory]
    if dff.empty:
        return pd.DataFrame(columns=["date"] + METRICS + ["risk_flag"])
    return (
        dff.groupby("date", as_index=False)[METRICS + ["risk_flag"]]
        .mean(numeric_only=True)
        .round(3)
    )


def segment_members(df: pd.DataFrame, risk_group: str, trajectory: str) -> pd.DataFrame:
    latest = latest_user_rows(df)
    if risk_group != "All":
        latest = latest[latest["diabetes_risk_group"] == risk_group]
    if trajectory != "All":
        latest = latest[latest["trajectory_label"] == trajectory]
    cols = [
        "user_id",
        "trajectory_label",
        "diabetes_risk_group",
        "calories_in",
        "sleep_hours",
        "steps",
        "fasting_glucose_mg_dl",
        "adherence_score",
        "risk_flag",
    ]
    return (
        latest[cols]
        .sort_values(
            ["risk_flag", "fasting_glucose_mg_dl", "steps"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
    )


def check_user_in_segment(df: pd.DataFrame, user_id: str, risk_group: str, trajectory: str) -> pd.DataFrame:
    latest = latest_user_rows(df)
    user_row = latest.loc[latest["user_id"] == user_id].copy()
    if user_row.empty:
        return pd.DataFrame([
            {
                "user_id": user_id,
                "user_risk_group": None,
                "user_trajectory_label": None,
                "selected_risk_group": risk_group,
                "selected_trajectory": trajectory,
                "belongs_to_selected_segment": False,
            }
        ])
    row = user_row.iloc[0]
    in_risk = risk_group == "All" or row["diabetes_risk_group"] == risk_group
    in_traj = trajectory == "All" or row["trajectory_label"] == trajectory
    belongs = in_risk and in_traj
    result = {
        "user_id": row["user_id"],
        "user_risk_group": row["diabetes_risk_group"],
        "user_trajectory_label": row["trajectory_label"],
        "selected_risk_group": risk_group,
        "selected_trajectory": trajectory,
        "belongs_to_selected_segment": belongs,
    }
    return pd.DataFrame([result])


def segment_user_timeseries(df: pd.DataFrame, risk_group: str, trajectory: str) -> pd.DataFrame:
    members = segment_members(df, risk_group, trajectory)
    if members.empty:
        return pd.DataFrame(columns=["date", "user_id"] + METRICS)
    user_ids = members["user_id"].tolist()
    cols = ["date", "user_id"] + METRICS
    return df.loc[df["user_id"].isin(user_ids), cols].copy().sort_values(["user_id", "date"]).reset_index(drop=True)