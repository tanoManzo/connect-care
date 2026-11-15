from typing import Optional
import json

import gradio as gr
import plotly.express as px
from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder

from app import demo, df
from analysis import (
    dataset_overview,
    cohort_trends,
    trajectory_counts,
    risk_group_counts,
    high_risk_users,
    user_timeseries,
    segment_trends,
    user_membership,
    check_user_in_segment,
    segment_members,
    segment_user_timeseries,
)

api = FastAPI(title="Connect Care Trajectory Service")


PLOT_LABELS = {
    "calories_in": "Calories In",
    "sleep_hours": "Sleep Hours",
    "steps": "Steps",
    "active_minutes": "Active Minutes",
    "weight_kg": "Weight (kg)",
    "fasting_glucose_mg_dl": "Fasting Glucose (mg/dL)",
    "adherence_score": "Adherence Score",
    "risk_flag": "Risk Flag",
}

VALID_METRICS = set(PLOT_LABELS.keys())


def df_records(dff):
    return jsonable_encoder(dff.to_dict(orient="records"))


def validate_metric(metric: str):
    if metric not in VALID_METRICS:
        raise HTTPException(status_code=400, detail=f"invalid metric: {metric}")


def fig_payload(fig):
    return json.loads(fig.to_json())


def ensure_user_exists(user_id: str):
    membership = user_membership(df, user_id)
    timeseries = user_timeseries(df, user_id)

    if membership.empty or timeseries.empty:
        raise HTTPException(status_code=404, detail=f"user_id {user_id} not found")

    return membership, timeseries.sort_values("date").copy()


@api.get("/")
def root():
    return {
        "message": "Connect Care Trajectory Service",
        "ui": "/trajectory",
        "health": "/api/health",
    }


@api.get("/api/health")
def health():
    return {"status": "ok"}


# -------------------------
# Overview
# -------------------------

@api.get("/api/overview")
def get_overview():
    return jsonable_encoder({
        "dataset_overview": dataset_overview(df).to_dict(orient="records"),
        "trajectory_counts": trajectory_counts(df).to_dict(orient="records"),
        "risk_group_counts": risk_group_counts(df).to_dict(orient="records"),
        "high_risk_users": high_risk_users(df).head(20).to_dict(orient="records"),
    })


@api.get("/api/overview/trajectories")
def get_trajectory_counts():
    return df_records(trajectory_counts(df))


@api.get("/api/overview/risk-groups")
def get_risk_group_counts():
    return df_records(risk_group_counts(df))


@api.get("/api/overview/high-risk-users")
def get_high_risk_users(limit: int = 20):
    return df_records(high_risk_users(df).head(limit))


# -------------------------
# Cohort
# -------------------------

@api.get("/api/cohort/trends")
def get_cohort_trends(metric: str = "calories_in"):
    trends = cohort_trends(df).sort_values("date").copy()

    if metric not in trends.columns:
        raise HTTPException(status_code=400, detail=f"invalid metric: {metric}")

    response = {
        "metric": metric,
        "rows": trends[["date", metric]].to_dict(orient="records"),
        "recent_rows": trends[["date", metric]].tail(20).to_dict(orient="records"),
    }
    return jsonable_encoder(response)


# -------------------------
# User
# -------------------------

@api.get("/api/users/{user_id}/summary")
def get_user_summary(user_id: str):
    membership, timeseries = ensure_user_exists(user_id)
    latest = timeseries.iloc[-1].to_dict()

    return jsonable_encoder({
        "membership": membership.iloc[0].to_dict(),
        "latest_metrics": latest,
    })


@api.get("/api/users/{user_id}/timeseries")
def get_user_timeseries(user_id: str):
    membership, timeseries = ensure_user_exists(user_id)

    return jsonable_encoder({
        "user_id": user_id,
        "membership": membership.iloc[0].to_dict(),
        "rows": timeseries.to_dict(orient="records"),
        "recent_rows": timeseries.tail(20).to_dict(orient="records"),
    })


@api.get("/api/users/{user_id}/context")
def get_user_context(user_id: str):
    membership, timeseries = ensure_user_exists(user_id)
    latest = timeseries.iloc[-1]
    recent_7 = timeseries.tail(7)

    metric_cols = [
        "calories_in",
        "sleep_hours",
        "steps",
        "active_minutes",
        "weight_kg",
        "fasting_glucose_mg_dl",
        "adherence_score",
        "risk_flag",
    ]

    recent_7_day_trend = {}
    for col in metric_cols:
        if col in timeseries.columns:
            start_val = recent_7.iloc[0][col]
            end_val = recent_7.iloc[-1][col]
            recent_7_day_trend[col] = {
                "start": start_val,
                "end": end_val,
                "delta": end_val - start_val,
                "mean": recent_7[col].mean(),
            }

    return jsonable_encoder({
        "user_id": user_id,
        "trajectory_label": membership.iloc[0].get("trajectory_label"),
        "diabetes_risk_group": membership.iloc[0].get("diabetes_risk_group"),
        "latest_metrics": latest.to_dict(),
        "recent_7_day_trend": recent_7_day_trend,
    })


# -------------------------
# Segments
# -------------------------

@api.get("/api/segments/trends")
def get_segment_trends(
    risk_group: str = "All",
    trajectory: str = "All",
    metric: str = "steps",
):
    dff = segment_trends(df, risk_group, trajectory).sort_values("date").copy()

    if dff.empty:
        return jsonable_encoder({
            "risk_group": risk_group,
            "trajectory": trajectory,
            "metric": metric,
            "rows": [],
            "recent_rows": [],
        })

    if metric not in dff.columns:
        raise HTTPException(status_code=400, detail=f"invalid metric: {metric}")

    return jsonable_encoder({
        "risk_group": risk_group,
        "trajectory": trajectory,
        "metric": metric,
        "rows": dff[["date", metric]].to_dict(orient="records"),
        "recent_rows": dff[["date", metric]].tail(20).to_dict(orient="records"),
    })


@api.get("/api/segments/members")
def get_segment_members(
    risk_group: str = "All",
    trajectory: str = "All",
):
    members = segment_members(df, risk_group, trajectory)
    return df_records(members)


@api.get("/api/segments/check-user")
def get_segment_user_check(
    user_id: str,
    risk_group: str = "All",
    trajectory: str = "All",
):
    membership_check = check_user_in_segment(df, user_id, risk_group, trajectory)

    if membership_check.empty:
        raise HTTPException(status_code=404, detail=f"user_id {user_id} not found")

    return jsonable_encoder(membership_check.iloc[0].to_dict())


@api.get("/api/segments/user-timeseries")
def get_segment_user_timeseries(
    risk_group: str = "All",
    trajectory: str = "All",
):
    dff = segment_user_timeseries(df, risk_group, trajectory)
    return df_records(dff)


# -------------------------
# Plot endpoints
# -------------------------

@api.get("/api/plots/cohort")
def get_cohort_plot(metric: str = "steps"):
    validate_metric(metric)
    trends = cohort_trends(df).sort_values("date").copy()

    if metric not in trends.columns:
        raise HTTPException(status_code=400, detail=f"invalid metric: {metric}")

    fig = px.line(
        trends,
        x="date",
        y=metric,
        title=f"Cohort Trend: {PLOT_LABELS[metric]}",
        markers=True,
    )
    fig.update_layout(
        template="plotly_white",
        xaxis_title="Date",
        yaxis_title=PLOT_LABELS[metric],
        margin=dict(l=40, r=20, t=60, b=40),
    )

    return jsonable_encoder({
        "chart_type": "plotly",
        "metric": metric,
        "figure": fig_payload(fig),
    })


@api.get("/api/plots/user/{user_id}")
def get_user_plot(user_id: str, metric: str = "steps"):
    validate_metric(metric)
    membership, timeseries = ensure_user_exists(user_id)

    if metric not in timeseries.columns:
        raise HTTPException(status_code=400, detail=f"invalid metric: {metric}")

    fig = px.line(
        timeseries,
        x="date",
        y=metric,
        title=f"User {user_id}: {PLOT_LABELS[metric]}",
        markers=True,
    )
    fig.update_layout(
        template="plotly_white",
        xaxis_title="Date",
        yaxis_title=PLOT_LABELS[metric],
        margin=dict(l=40, r=20, t=60, b=40),
    )

    return jsonable_encoder({
        "chart_type": "plotly",
        "user_id": user_id,
        "trajectory_label": membership.iloc[0].get("trajectory_label"),
        "diabetes_risk_group": membership.iloc[0].get("diabetes_risk_group"),
        "metric": metric,
        "figure": fig_payload(fig),
    })


@api.get("/api/plots/segment")
def get_segment_plot(
    risk_group: str = "All",
    trajectory: str = "All",
    metric: str = "steps",
):
    validate_metric(metric)
    dff = segment_trends(df, risk_group, trajectory).sort_values("date").copy()

    if dff.empty:
        return jsonable_encoder({
            "chart_type": "plotly",
            "risk_group": risk_group,
            "trajectory": trajectory,
            "metric": metric,
            "figure": {
                "data": [],
                "layout": {"title": "No data for selected filters"},
            },
        })

    if metric not in dff.columns:
        raise HTTPException(status_code=400, detail=f"invalid metric: {metric}")

    fig = px.line(
        dff,
        x="date",
        y=metric,
        title=f"Segment Trend: {PLOT_LABELS[metric]}",
        markers=True,
    )
    fig.update_layout(
        template="plotly_white",
        xaxis_title="Date",
        yaxis_title=PLOT_LABELS[metric],
        margin=dict(l=40, r=20, t=60, b=40),
    )

    return jsonable_encoder({
        "chart_type": "plotly",
        "risk_group": risk_group,
        "trajectory": trajectory,
        "metric": metric,
        "figure": fig_payload(fig),
    })


# -------------------------
# Mount Gradio
# -------------------------

app = gr.mount_gradio_app(api, demo, path="/trajectory")