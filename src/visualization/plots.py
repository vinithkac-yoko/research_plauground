"""Visualization utilities for VLA playground."""
from typing import Optional

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import matplotlib.figure


# ------------------------------------------------------------------
# Training curves
# ------------------------------------------------------------------

def plot_training_curves(history: list[dict],
                         metrics: list[str] = None) -> go.Figure:
    if not metrics:
        metrics = ["train_loss", "val_loss"]

    fig = make_subplots(rows=1, cols=1)
    colors = px.colors.qualitative.Plotly

    for i, metric in enumerate(metrics):
        xs = [r["epoch"] for r in history if metric in r]
        ys = [r[metric] for r in history if metric in r]
        if not xs:
            continue
        fig.add_trace(go.Scatter(
            x=xs, y=ys, name=metric,
            mode="lines+markers",
            line=dict(color=colors[i % len(colors)], width=2),
        ))

    fig.update_layout(
        title="Training Curves",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        hovermode="x unified",
        template="plotly_dark",
        height=400,
    )
    return fig


def plot_lr_schedule(history: list[dict]) -> go.Figure:
    xs = [r["epoch"] for r in history if "lr" in r]
    ys = [r["lr"] for r in history if "lr" in r]
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines",
                               line=dict(color="#00CC96", width=2)))
    fig.update_layout(title="Learning Rate Schedule",
                      xaxis_title="Epoch", yaxis_title="LR",
                      template="plotly_dark", height=300)
    return fig


# ------------------------------------------------------------------
# Action analysis
# ------------------------------------------------------------------

def plot_action_comparison(pred: np.ndarray, target: np.ndarray,
                           dim_names: list[str] = None) -> go.Figure:
    """Compare predicted vs ground-truth actions over a rollout.

    pred/target: (T, A)
    """
    T, A = target.shape
    if dim_names is None:
        dim_names = [f"dim_{i}" for i in range(A)]

    fig = make_subplots(rows=A, cols=1, shared_xaxes=True,
                        subplot_titles=dim_names, vertical_spacing=0.03)

    for a in range(A):
        row = a + 1
        fig.add_trace(go.Scatter(x=list(range(T)), y=target[:, a].tolist(),
                                 name="target", line=dict(color="#636EFA"),
                                 legendgroup="target",
                                 showlegend=(a == 0)), row=row, col=1)
        fig.add_trace(go.Scatter(x=list(range(T)), y=pred[:, a].tolist(),
                                 name="predicted", line=dict(color="#EF553B", dash="dash"),
                                 legendgroup="pred",
                                 showlegend=(a == 0)), row=row, col=1)

    fig.update_layout(title="Action Prediction vs Ground Truth",
                      template="plotly_dark", height=150 * A)
    return fig


def plot_action_distribution(actions: np.ndarray,
                              dim_names: list[str] = None) -> go.Figure:
    """Distribution of actions across the dataset. actions: (N, A)"""
    N, A = actions.shape
    if dim_names is None:
        dim_names = [f"dim_{i}" for i in range(A)]

    fig = make_subplots(rows=1, cols=A, subplot_titles=dim_names)
    for a in range(A):
        fig.add_trace(go.Histogram(x=actions[:, a].tolist(), nbinsx=40,
                                   name=dim_names[a], showlegend=False),
                      row=1, col=a + 1)

    fig.update_layout(title="Action Distribution",
                      template="plotly_dark", height=350)
    return fig


def plot_episode_lengths(lengths: list[int]) -> go.Figure:
    fig = go.Figure(go.Histogram(x=lengths, nbinsx=30,
                                 marker_color="#00CC96"))
    fig.update_layout(title="Episode Length Distribution",
                      xaxis_title="Length (steps)",
                      yaxis_title="Count",
                      template="plotly_dark", height=300)
    return fig


# ------------------------------------------------------------------
# Dataset / image utilities
# ------------------------------------------------------------------

def plot_dataset_stats(stats: dict) -> go.Figure:
    """Bar chart of per-dimension action mean ± std."""
    dims = list(range(len(stats["action_mean"])))
    means = stats["action_mean"]
    stds = stats["action_std"]

    fig = go.Figure([
        go.Bar(name="mean", x=dims, y=means,
               error_y=dict(type="data", array=stds),
               marker_color="#636EFA"),
    ])
    fig.update_layout(title="Action Statistics per Dimension",
                      xaxis_title="Action Dim",
                      yaxis_title="Value",
                      template="plotly_dark", height=350)
    return fig


def tensor_to_image(tensor) -> np.ndarray:
    """Convert a normalized (C, H, W) tensor to uint8 HWC for display."""
    from src.data.transforms import denormalize
    import torch
    img = denormalize(tensor).permute(1, 2, 0).numpy()
    return (img * 255).clip(0, 255).astype(np.uint8)


# ------------------------------------------------------------------
# Experiment comparison
# ------------------------------------------------------------------

def plot_experiment_comparison(runs: list[dict], metric: str = "val_loss") -> go.Figure:
    names = [r.get("run_name", r["run_id"][:8]) for r in runs]
    values = [r["metrics"].get(metric, None) for r in runs]
    valid = [(n, v) for n, v in zip(names, values) if v is not None]
    if not valid:
        fig = go.Figure()
        fig.update_layout(title=f"No data for metric: {metric}")
        return fig

    ns, vs = zip(*valid)
    fig = go.Figure(go.Bar(x=list(ns), y=list(vs), marker_color="#AB63FA"))
    fig.update_layout(title=f"Experiment Comparison — {metric}",
                      xaxis_title="Run", yaxis_title=metric,
                      template="plotly_dark", height=350)
    return fig
