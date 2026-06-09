"""VLA Model Research Playground — Streamlit interactive UI.

Run with:
    streamlit run app/playground.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from src.data.dataset import VLADataset
from src.data.transforms import get_image_transforms
from src.experiments.tracker import ExperimentTracker
from src.models.vla import VLAModel
from src.visualization.plots import (
    plot_action_comparison,
    plot_action_distribution,
    plot_dataset_stats,
    plot_episode_lengths,
    plot_experiment_comparison,
    plot_training_curves,
    tensor_to_image,
)

# ──────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="VLA Research Playground",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────
# Session state helpers
# ──────────────────────────────────────────────────────────────────────

def _init_state():
    defaults = {
        "cfg": None,
        "dataset_train": None,
        "dataset_val": None,
        "model": None,
        "history": [],
        "training_active": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()

# ──────────────────────────────────────────────────────────────────────
# Sidebar — configuration
# ──────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Configuration")

    cfg_path = Path(__file__).parent.parent / "config" / "default.yaml"
    base_cfg = OmegaConf.load(cfg_path)

    st.subheader("Model")
    vision_type = st.selectbox("Vision encoder", ["clip", "resnet"], index=0)
    lang_type = st.selectbox("Language encoder", ["clip", "distilbert"], index=0)
    fusion_type = st.selectbox("Fusion", ["concat_mlp", "cross_attn"], index=0)
    action_head = st.selectbox("Action head", ["mlp", "diffusion"], index=0)
    action_dim = st.slider("Action dim", 3, 14, 7)
    pred_horizon = st.slider("Pred horizon", 1, 16, 1)
    hidden_dim = st.select_slider("Hidden dim", [128, 256, 512, 1024], value=512)

    st.subheader("Training")
    lr = st.number_input("Learning rate", value=1e-4, format="%.2e")
    max_epochs = st.slider("Max epochs", 1, 200, 50)
    batch_size = st.slider("Batch size", 4, 128, 32)
    mixed_precision = st.checkbox("Mixed precision (AMP)", value=True)

    st.subheader("Experiment")
    exp_name = st.text_input("Experiment name", value="vla_baseline")

    if st.button("Apply config", type="primary"):
        cfg = OmegaConf.merge(base_cfg, OmegaConf.create({
            "model": {
                "vision_encoder": {"type": vision_type, "hidden_dim": hidden_dim},
                "language_encoder": {"type": lang_type, "hidden_dim": hidden_dim},
                "fusion": {"type": fusion_type, "hidden_dim": hidden_dim},
                "action_head": {
                    "type": action_head, "action_dim": action_dim,
                    "pred_horizon": pred_horizon,
                },
            },
            "data": {"action_dim": action_dim, "pred_horizon": pred_horizon,
                     "batch_size": batch_size},
            "training": {"learning_rate": lr, "max_epochs": max_epochs,
                         "mixed_precision": mixed_precision},
            "experiment": {"name": exp_name},
        }))
        st.session_state.cfg = cfg
        st.session_state.model = None   # reset on config change
        st.session_state.history = []
        st.success("Config applied.")

# ──────────────────────────────────────────────────────────────────────
# Tabs
# ──────────────────────────────────────────────────────────────────────

tab_overview, tab_data, tab_model, tab_train, tab_inference, tab_experiments = st.tabs([
    "🏠 Overview", "📦 Dataset", "🧠 Model", "🏋️ Training", "🔍 Inference", "📊 Experiments"
])

cfg = st.session_state.cfg or base_cfg

# ══════════════════════════════════════════════════════════════════════
# OVERVIEW
# ══════════════════════════════════════════════════════════════════════

with tab_overview:
    st.title("🤖 VLA Model Research Playground")
    st.markdown("""
    A full-featured research environment for building **Vision-Language-Action (VLA)** models.

    VLA models take an **image observation** + **language instruction** as input and predict
    **robot actions** — the core backbone of modern robot manipulation systems (RT-2, OpenVLA, π₀).

    ---
    ### Architecture overview
    """)

    cols = st.columns(3)
    with cols[0]:
        st.info("**Vision Encoder**\nCLIP ViT / ResNet\n→ visual features")
    with cols[1]:
        st.info("**Language Encoder**\nCLIP Text / DistilBERT\n→ instruction embedding")
    with cols[2]:
        st.info("**Action Head**\nMLP / Diffusion\n→ continuous actions")

    st.markdown("---\n### Quick start")
    st.code("""
# 1. Configure — use the sidebar ↖

# 2. Load dataset
#    Dataset tab → click "Load / regenerate dataset"

# 3. Build model
#    Model tab → click "Build model"

# 4. Train
#    Training tab → click "Start training"

# 5. Run inference
#    Inference tab → select episode, compare predictions

# 6. Compare experiments
#    Experiments tab → view all MLflow runs
""", language="markdown")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    st.metric("Device", device.upper())

# ══════════════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════════════

with tab_data:
    st.header("Dataset Explorer")

    col1, col2 = st.columns([2, 1])
    with col1:
        data_root = st.text_input("Dataset root", value=str(cfg.data.root))
    with col2:
        if st.button("Load / regenerate dataset"):
            with st.spinner("Loading…"):
                transform_train = get_image_transforms(cfg.data.image_size, "train")
                transform_val = get_image_transforms(cfg.data.image_size, "val")
                st.session_state.dataset_train = VLADataset(
                    data_root, split="train",
                    transform=transform_train,
                    action_dim=cfg.data.action_dim,
                    obs_horizon=cfg.data.obs_horizon,
                    pred_horizon=cfg.data.pred_horizon,
                )
                st.session_state.dataset_val = VLADataset(
                    data_root, split="val",
                    transform=transform_val,
                    action_dim=cfg.data.action_dim,
                    obs_horizon=cfg.data.obs_horizon,
                    pred_horizon=cfg.data.pred_horizon,
                )
            st.success("Dataset loaded.")

    ds = st.session_state.dataset_train
    if ds is None:
        st.info("Click 'Load / regenerate dataset' to get started (synthetic data will be generated automatically).")
    else:
        stats = ds.get_stats()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Train episodes", stats["num_episodes"])
        m2.metric("Train samples", stats["num_samples"])
        m3.metric("Val episodes", len(st.session_state.dataset_val._episodes))
        m4.metric("Val samples", len(st.session_state.dataset_val))

        st.plotly_chart(plot_episode_lengths(stats["episode_lengths"]),
                        use_container_width=True)
        st.plotly_chart(plot_dataset_stats(stats), use_container_width=True)

        st.subheader("Sample episode viewer")
        ep_idx = st.slider("Episode", 0, stats["num_episodes"] - 1, 0)
        ep = ds.get_episode(ep_idx)
        st.markdown(f"**Instruction:** `{ep.language}`  |  **Length:** {len(ep)} steps")

        t_idx = st.slider("Timestep", 0, len(ep) - 1, 0)
        img_col, act_col = st.columns([1, 2])
        with img_col:
            st.image(ep.images[t_idx], caption=f"t={t_idx}", use_column_width=True)
        with act_col:
            if ep.actions is not None:
                actions_np = ep.actions  # (T, A)
                T_show = min(len(ep), 60)
                pred_dummy = actions_np[:T_show] + np.random.randn(*actions_np[:T_show].shape) * 0.1
                fig = plot_action_comparison(pred_dummy, actions_np[:T_show])
                st.plotly_chart(fig, use_container_width=True)

        all_actions = np.concatenate([e.actions for e in ds._episodes[:50]], axis=0)
        st.plotly_chart(plot_action_distribution(all_actions), use_container_width=True)

        st.subheader("Instructions in dataset")
        st.write(stats["instructions"])

# ══════════════════════════════════════════════════════════════════════
# MODEL
# ══════════════════════════════════════════════════════════════════════

with tab_model:
    st.header("Model Architecture")

    if st.button("Build model"):
        with st.spinner("Instantiating model…"):
            try:
                model = VLAModel(cfg)
                st.session_state.model = model
                st.success("Model built.")
            except Exception as e:
                st.error(f"Failed to build model: {e}")

    model = st.session_state.model
    if model is None:
        st.info("Click 'Build model' to instantiate the VLA model.")
    else:
        param_info = model.count_parameters()
        c1, c2, c3 = st.columns(3)
        c1.metric("Total params", f"{param_info['total']:,}")
        c2.metric("Trainable", f"{param_info['trainable']:,}")
        c3.metric("Frozen", f"{param_info['frozen']:,}")

        st.subheader("Architecture summary")
        st.code(str(model), language="text")

        st.subheader("Current config")
        st.json(OmegaConf.to_container(cfg.model, resolve=True))

# ══════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════

with tab_train:
    st.header("Training")

    if st.session_state.model is None:
        st.warning("Build a model first in the **Model** tab.")
    elif st.session_state.dataset_train is None:
        st.warning("Load a dataset first in the **Dataset** tab.")
    else:
        if st.button("🚀 Start training", disabled=st.session_state.training_active):
            from src.training.trainer import Trainer

            st.session_state.training_active = True
            st.session_state.history = []

            train_loader = DataLoader(
                st.session_state.dataset_train,
                batch_size=cfg.data.batch_size,
                shuffle=True,
                num_workers=0,
            )
            val_loader = DataLoader(
                st.session_state.dataset_val,
                batch_size=cfg.data.batch_size,
                shuffle=False,
                num_workers=0,
            )

            progress_bar = st.progress(0, text="Training…")
            chart_placeholder = st.empty()

            def on_epoch_end(record):
                st.session_state.history.append(record)
                epoch = record["epoch"]
                max_ep = cfg.training.max_epochs
                progress_bar.progress(epoch / max_ep,
                                       text=f"Epoch {epoch}/{max_ep}  —  loss: {record.get('train_loss', 0):.4f}")
                if len(st.session_state.history) > 1:
                    fig = plot_training_curves(st.session_state.history)
                    chart_placeholder.plotly_chart(fig, use_container_width=True)

            tracker = ExperimentTracker(
                tracking_uri=str(cfg.experiment.tracking_uri),
                experiment_name=cfg.experiment.name,
            )
            trainer = Trainer(
                model=st.session_state.model,
                cfg=cfg,
                train_loader=train_loader,
                val_loader=val_loader,
                tracker=tracker,
                on_epoch_end=on_epoch_end,
            )
            try:
                trainer.train()
                st.success(f"Training complete! Best val loss: {trainer.best_val_loss:.4f}")
            except Exception as e:
                st.error(f"Training error: {e}")
            finally:
                tracker.end()
                st.session_state.training_active = False

    if st.session_state.history:
        st.subheader("Training history")
        st.plotly_chart(
            plot_training_curves(st.session_state.history,
                                 metrics=["train_loss", "val_loss"]),
            use_container_width=True,
        )
        st.dataframe(pd.DataFrame(st.session_state.history))

# ══════════════════════════════════════════════════════════════════════
# INFERENCE
# ══════════════════════════════════════════════════════════════════════

with tab_inference:
    st.header("Inference")

    if st.session_state.model is None:
        st.warning("Build (and optionally train) a model first.")
    elif st.session_state.dataset_val is None:
        st.warning("Load a dataset first.")
    else:
        ds_val = st.session_state.dataset_val
        ep_idx = st.slider("Episode (val)", 0, len(ds_val._episodes) - 1, 0,
                           key="inf_ep")
        ep = ds_val.get_episode(ep_idx)
        st.markdown(f"**Instruction:** `{ep.language}`")

        t_idx = st.slider("Timestep", 0, len(ep) - 1, 0, key="inf_t")

        if st.button("Run prediction"):
            sample = ds_val[ds_val._samples.index((ep_idx, t_idx))
                            if (ep_idx, t_idx) in ds_val._samples else 0]
            device = next(st.session_state.model.parameters()).device
            img_tensor = sample["image"].unsqueeze(0).to(device)
            language = [sample["language"]]

            pred = st.session_state.model.predict(img_tensor, language)
            pred_np = pred[0].cpu().numpy()    # (pred_horizon, action_dim)
            target_np = sample["actions"].numpy()  # (pred_horizon, action_dim)

            c1, c2 = st.columns([1, 2])
            with c1:
                st.image(ep.images[t_idx], caption=f"t={t_idx}", use_column_width=True)
            with c2:
                st.markdown("#### Predicted vs Target actions")
                rows = []
                for h in range(pred_np.shape[0]):
                    for a in range(pred_np.shape[1]):
                        rows.append({
                            "horizon": h, "dim": a,
                            "predicted": float(pred_np[h, a]),
                            "target": float(target_np[h, a]),
                            "error": float(abs(pred_np[h, a] - target_np[h, a])),
                        })
                st.dataframe(pd.DataFrame(rows))

                mae = float(np.abs(pred_np - target_np).mean())
                st.metric("MAE", f"{mae:.4f}")

# ══════════════════════════════════════════════════════════════════════
# EXPERIMENTS
# ══════════════════════════════════════════════════════════════════════

with tab_experiments:
    st.header("Experiment Tracker")

    tracking_uri = str(cfg.experiment.tracking_uri)
    exp_name_filter = st.text_input("Experiment name", value=cfg.experiment.name,
                                    key="exp_filter")

    if st.button("Refresh runs"):
        st.session_state["runs"] = ExperimentTracker.list_runs(tracking_uri, exp_name_filter)

    runs = st.session_state.get("runs", [])
    if not runs:
        st.info("No runs found. Train a model first, or click 'Refresh runs'.")
    else:
        st.metric("Total runs", len(runs))

        metric_cols = sorted({k for r in runs for k in r["metrics"]})
        compare_metric = st.selectbox("Compare metric", metric_cols or ["val_loss"])
        st.plotly_chart(plot_experiment_comparison(runs, compare_metric),
                        use_container_width=True)

        rows = []
        for r in runs:
            row = {"run_name": r["run_name"], "status": r["status"]}
            row.update(r["metrics"])
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        st.subheader("Run details")
        run_names = [r["run_name"] for r in runs]
        selected = st.selectbox("Select run", run_names)
        sel_run = next(r for r in runs if r["run_name"] == selected)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Metrics**")
            st.json(sel_run["metrics"])
        with c2:
            st.markdown("**Params**")
            st.json(sel_run["params"])
