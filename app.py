from __future__ import annotations
import os
import gradio as gr
import pandas as pd
import plotly.express as px
from analysis import (
    load_data,
    dataset_overview,
    cohort_trends,
    trajectory_counts,
    risk_group_counts,
    high_risk_users,
    user_timeseries,
    segment_trends,
)

DATA_PATH = "data/connect_care_synthetic_100_users_90_days.csv"
df = load_data(DATA_PATH)
user_choices = sorted(df["user_id"].unique().tolist())
risk_choices = ["All"] + sorted(df["diabetes_risk_group"].dropna().unique().tolist())
traj_choices = ["All"] + sorted(df["trajectory_label"].dropna().unique().tolist())


def make_overview():
    return dataset_overview(df), trajectory_counts(df), risk_group_counts(df), high_risk_users(df).head(20)


def plot_cohort(metric: str):
    trends = cohort_trends(df)
    fig = px.line(trends, x="date", y=metric, title=f"Cohort trend: {metric}")
    fig.update_layout(template="plotly_white", height=420)
    return fig, trends.tail(20)


def plot_user(user_id: str):
    dff = user_timeseries(df, user_id)
    fig = px.line(
        dff,
        x="date",
        y=["calories_in", "sleep_hours", "steps", "fasting_glucose_mg_dl"],
        title=f"User trajectory: {user_id}",
    )
    fig.update_layout(template="plotly_white", height=500)
    return fig, dff.tail(20)


def plot_segment(risk_group: str, trajectory: str, metric: str):
    dff = segment_trends(df, risk_group, trajectory)
    if dff.empty:
        return px.line(title="No data for selected filters"), dff
    fig = px.line(dff, x="date", y=metric, title=f"Segment trend: {metric}")
    fig.update_layout(template="plotly_white", height=420)
    return fig, dff.tail(20)


with gr.Blocks(title="Connect Care Trajectory Dashboard") as demo:
    gr.Markdown("# Connect Care Trajectory Dashboard")
    gr.Markdown("Interactive analysis for synthetic user trajectories across calories, sleep, activity, adherence, and diabetes-related risk.")

    with gr.Tab("Overview"):
        btn1 = gr.Button("Load overview")
        overview_tbl = gr.Dataframe(label="Dataset overview")
        traj_tbl = gr.Dataframe(label="Trajectory distribution")
        risk_tbl = gr.Dataframe(label="Risk group distribution")
        highrisk_tbl = gr.Dataframe(label="Recent high-risk users")
        btn1.click(make_overview, outputs=[overview_tbl, traj_tbl, risk_tbl, highrisk_tbl])

    with gr.Tab("Cohort trends"):
        metric_dd = gr.Dropdown(choices=["calories_in", "sleep_hours", "steps", "active_minutes", "fasting_glucose_mg_dl", "adherence_score", "risk_flag"], value="calories_in", label="Metric")
        btn2 = gr.Button("Plot cohort trend")
        cohort_plot = gr.Plot(label="Cohort trend plot")
        cohort_table = gr.Dataframe(label="Recent cohort trend rows")
        btn2.click(plot_cohort, inputs=[metric_dd], outputs=[cohort_plot, cohort_table])

    with gr.Tab("User explorer"):
        user_dd = gr.Dropdown(choices=user_choices, value=user_choices[0], label="User")
        btn3 = gr.Button("Plot user trajectory")
        user_plot = gr.Plot(label="User trend plot")
        user_table = gr.Dataframe(label="Recent user rows")
        btn3.click(plot_user, inputs=[user_dd], outputs=[user_plot, user_table])

    with gr.Tab("Segments"):
        risk_dd = gr.Dropdown(choices=risk_choices, value="All", label="Risk group")
        traj_dd = gr.Dropdown(choices=traj_choices, value="All", label="Trajectory")
        seg_metric_dd = gr.Dropdown(choices=["calories_in", "sleep_hours", "steps", "active_minutes", "fasting_glucose_mg_dl", "adherence_score", "risk_flag"], value="steps", label="Metric")
        btn4 = gr.Button("Plot segment trend")
        seg_plot = gr.Plot(label="Segment trend plot")
        seg_table = gr.Dataframe(label="Recent segment rows")
        btn4.click(plot_segment, inputs=[risk_dd, traj_dd, seg_metric_dd], outputs=[seg_plot, seg_table])

if __name__ == "__main__":
    demo.launch()