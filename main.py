"""
main.py — Compresso Streamlit UI.

Computation lives in compresso/core.py; REST API lives in api.py.
Run:  streamlit run main.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim

# ── Core imports ──────────────────────────────────────────────────────────────
# ── Paper baselines (Chen & Selvan, 2025 — Table 1) ──────────────────────────
# All methods use k=50 on the FULL dataset (MNIST=60k, CIFAR-10=50k).
# Compression shown as % reduction from full dataset.
# Worst-class acc not reported in the paper → NaN.
_PAPER_BASELINES = {
    "MNIST": [
        {"Config": "Craig†",    "Clean Acc (%)": 87.02, "Robust Acc (%)": 72.45, "Compression (%)": 99.9},
        {"Config": "Forget†",   "Clean Acc (%)": 90.62, "Robust Acc (%)": 75.95, "Compression (%)": 99.9},
        {"Config": "GLISTER†",  "Clean Acc (%)": 69.06, "Robust Acc (%)": 53.95, "Compression (%)": 99.9},
        {"Config": "GradM†",    "Clean Acc (%)": 91.24, "Robust Acc (%)": 86.46, "Compression (%)": 99.9},
        {"Config": "GraNd†",    "Clean Acc (%)": 54.87, "Robust Acc (%)": 30.15, "Compression (%)": 99.9},
        {"Config": "Herding†",  "Clean Acc (%)": 62.87, "Robust Acc (%)": 45.39, "Compression (%)": 99.9},
        {"Config": "SubMod†",   "Clean Acc (%)": 82.22, "Robust Acc (%)": 75.40, "Compression (%)": 99.9},
        {"Config": "Rand†",     "Clean Acc (%)": 95.15, "Robust Acc (%)": 92.50, "Compression (%)": 99.9},
        {"Config": "MCS†",      "Clean Acc (%)": 96.42, "Robust Acc (%)": 92.83, "Compression (%)": 99.9},
        {"Config": "DM†",       "Clean Acc (%)": 96.70, "Robust Acc (%)": 91.20, "Compression (%)": 99.9},
        {"Config": "GM†",       "Clean Acc (%)": 96.54, "Robust Acc (%)": 83.68, "Compression (%)": 99.9},
        {"Config": "TM†",       "Clean Acc (%)": 95.93, "Robust Acc (%)": 82.84, "Compression (%)": 99.9},
    ],
    "CIFAR-10": [
        {"Config": "Craig†",    "Clean Acc (%)": 29.24, "Robust Acc (%)":  9.01, "Compression (%)": 99.9},
        {"Config": "Forget†",   "Clean Acc (%)": 32.14, "Robust Acc (%)":  8.88, "Compression (%)": 99.9},
        {"Config": "GLISTER†",  "Clean Acc (%)": 25.96, "Robust Acc (%)":  5.79, "Compression (%)": 99.9},
        {"Config": "GradM†",    "Clean Acc (%)": 27.53, "Robust Acc (%)":  5.83, "Compression (%)": 99.9},
        {"Config": "GraNd†",    "Clean Acc (%)": 19.54, "Robust Acc (%)":  2.62, "Compression (%)": 99.9},
        {"Config": "Herding†",  "Clean Acc (%)": 31.02, "Robust Acc (%)":  7.96, "Compression (%)": 99.9},
        {"Config": "SubMod†",   "Clean Acc (%)": 38.21, "Robust Acc (%)":  9.14, "Compression (%)": 99.9},
        {"Config": "Rand†",     "Clean Acc (%)": 32.29, "Robust Acc (%)":  8.79, "Compression (%)": 99.9},
        {"Config": "MCS†",      "Clean Acc (%)": 24.88, "Robust Acc (%)":  5.26, "Compression (%)": 99.9},
        {"Config": "DM†",       "Clean Acc (%)": 32.59, "Robust Acc (%)":  2.68, "Compression (%)": 99.9},
        {"Config": "GM†",       "Clean Acc (%)": 30.67, "Robust Acc (%)":  0.73, "Compression (%)": 99.9},
        {"Config": "TM†",       "Clean Acc (%)": 30.62, "Robust Acc (%)":  0.87, "Compression (%)": 99.9},
    ],
}

# ── SBERT paper (Reimers & Gurevych, 2019) text baselines ────────────────────
# Keyed by (dataset, embedding_type) → single reference row.
# SBERT values: Table 5 (SentEval accuracy, 10-fold CV, logistic reg., full dataset).
# TF-IDF proxy: Avg. GloVe (Table 5) — closest bag-of-words equivalent.
# STS Benchmark: Table 2 (Spearman×100). No TF-IDF/GloVe STS-B entry in paper → omitted.
# Note: paper uses logreg; Compresso uses MLP — MLP can exceed these even on a small coreset.
_SBERT_PAPER_BASELINES = {
    # (dataset, embedding) : {Config, Clean Acc (%), Robust Acc (%), Compression (%)}
    ("MR",            "sbert"):  {"Config": "SBERT-NLI-base†", "Clean Acc (%)": 83.64, "Robust Acc (%)": float("nan"), "Compression (%)": 0.0},
    ("MR",            "tfidf"):  {"Config": "Avg. GloVe†",     "Clean Acc (%)": 77.25, "Robust Acc (%)": float("nan"), "Compression (%)": 0.0},
    ("SST-2",         "sbert"):  {"Config": "SBERT-NLI-base†", "Clean Acc (%)": 88.96, "Robust Acc (%)": float("nan"), "Compression (%)": 0.0},
    ("SST-2",         "tfidf"):  {"Config": "Avg. GloVe†",     "Clean Acc (%)": 80.18, "Robust Acc (%)": float("nan"), "Compression (%)": 0.0},
    ("TREC",          "sbert"):  {"Config": "SBERT-NLI-base†", "Clean Acc (%)": 89.60, "Robust Acc (%)": float("nan"), "Compression (%)": 0.0},
    ("TREC",          "tfidf"):  {"Config": "Avg. GloVe†",     "Clean Acc (%)": 83.00, "Robust Acc (%)": float("nan"), "Compression (%)": 0.0},
    ("MRPC",          "sbert"):  {"Config": "SBERT-NLI-base†", "Clean Acc (%)": 76.00, "Robust Acc (%)": float("nan"), "Compression (%)": 0.0},
    ("MRPC",          "tfidf"):  {"Config": "Avg. GloVe†",     "Clean Acc (%)": 72.87, "Robust Acc (%)": float("nan"), "Compression (%)": 0.0},
    ("STS Benchmark", "sbert"):  {"Config": "SBERT-NLI-base†", "Clean Acc (%)": 77.03, "Robust Acc (%)": float("nan"), "Compression (%)": 0.0},
    # AG News: Zhang et al. (2015) n-gram TF-IDF; BERT fine-tuned (Devlin et al. 2019)
    ("AG News",       "tfidf"):  {"Config": "n-gram TF-IDF†", "Clean Acc (%)": 92.0,  "Robust Acc (%)": float("nan"), "Compression (%)": 0.0},
    ("AG News",       "sbert"):  {"Config": "BERT fine-tuned†","Clean Acc (%)": 94.9,  "Robust Acc (%)": float("nan"), "Compression (%)": 0.0},
}

from compresso.core import (
    RobustClassifier,
    _DEFAULT_CUSTOM_TEXT,
    _SBERT_DATASETS,
    compute_mfc as _compute_mfc,
    compute_mfc_fixed_k as _compute_mfc_fixed_k,
    compute_pareto_front,
    fgsm_attack,
    get_projection as _get_projection,
    load_dataset as _load_dataset,
    log_terminal,
    vector_to_base64,
)

# ── Streamlit-cached wrappers ─────────────────────────────────────────────────

@st.cache_data
def compute_mfc(vectors, eta, metric="L2"):
    return _compute_mfc(vectors, eta, metric)

@st.cache_data
def compute_mfc_fixed_k(vectors, k, metric="L2"):
    return _compute_mfc_fixed_k(vectors, k, metric)

@st.cache_data
def load_dataset(dataset_name, n_samples=1000, local_path=None, custom_text=None,
                 n_clusters=3, embedding="tfidf",
                 sbert_model="paraphrase-multilingual-MiniLM-L12-v2",
                 hf_dataset_name="", hf_text_column="text", hf_split="train"):
    return _load_dataset(dataset_name, n_samples, local_path, custom_text,
                         n_clusters, embedding, sbert_model,
                         hf_dataset_name, hf_text_column, hf_split)

@st.cache_data
def get_projection(vectors, method="PCA"):
    return _get_projection(vectors, method)


# ── Streamlit app ─────────────────────────────────────────────────────────────

def main():
    st.set_page_config(page_title="Compresso Explorer", layout="wide")
    st.title("🛡️ Compresso: MFC Analysis Tool")
    st.markdown("This tool implements the Minimal Finite Covering (MFC) algorithm to generate a discrete skeleton of a dataset for robust optimization.")

    with st.sidebar:
        st.header("Data Source")
        _SENTEVAL_TASKS = ["SST-2", "TREC", "MR", "MRPC"]
        dataset_choice = st.selectbox(
            "Manifold",
            ["2D Toy Manifold", "FashionMNIST", "MNIST", "CIFAR-10",
             "AG News", "STS Benchmark", "SentEval", "Custom Text", "Local Folder"],
        )
        # For SentEval, resolve to the actual task name
        senteval_task = None
        if dataset_choice == "SentEval":
            senteval_task = st.selectbox("Task", _SENTEVAL_TASKS, key="senteval_task")
            dataset_choice = senteval_task   # use the task name directly for loading
        local_path = None
        custom_text_input = None
        n_clusters_custom = 3

        if dataset_choice == "Local Folder":
            local_path = st.text_input("Local Directory Path")
        elif dataset_choice == "Custom Text":
            custom_text_input = st.text_area(
                "Paste any text — split automatically on . and ,",
                value=_DEFAULT_CUSTOM_TEXT, height=220,
            )
            n_clusters_custom = st.slider("Clusters (k)", 1, 10, 3, key="n_clusters_custom")

        # Actual train-split sizes; slider defaults to full dataset
        _DATASET_N = {
            "2D Toy Manifold":  2_000,
            "MNIST":           60_000,
            "FashionMNIST":    60_000,
            "CIFAR-10":        50_000,
            "AG News":        120_000,
            "STS Benchmark":    5_749,
            "SST-2":           67_349,
            "TREC":             5_452,
            "MR":               8_530,
            "MRPC":             3_668,
        }
        _max_n    = _DATASET_N.get(dataset_choice, 5_000)
        _default_n = _max_n
        n_samples = st.slider("Population (N)", 100, _max_n, _default_n)

        # Embedding selector — only shown for text datasets
        _sbert_paper_datasets = set(_SBERT_DATASETS.keys())
        is_text = dataset_choice in ("AG News", "Custom Text") or dataset_choice in _sbert_paper_datasets
        embedding = "tfidf"
        sbert_model_name = "paraphrase-multilingual-MiniLM-L12-v2"
        if is_text:
            st.divider()
            st.header("Text Embedding")
            # AG News + SBERT-paper datasets: default SBERT (matches paper), TF-IDF still available
            if dataset_choice in ("AG News",) or dataset_choice in _sbert_paper_datasets:
                st.info("SBERT is recommended — matches the original paper embedding.")
                emb_choice = st.radio(
                    "Method",
                    ["SBERT (semantic)", "TF-IDF (fast)"],
                    horizontal=True,
                    key="emb_choice",
                )
                embedding = "sbert" if emb_choice.startswith("SBERT") else "tfidf"
            else:
                emb_choice = st.radio(
                    "Method",
                    ["TF-IDF (fast)", "SBERT (semantic)"],
                    horizontal=True,
                    key="emb_choice",
                    help="SBERT produces dense semantic vectors — semantically similar sentences cluster together regardless of wording. First run downloads the model (~90–500 MB).",
                )
                embedding = "sbert" if emb_choice.startswith("SBERT") else "tfidf"
            if embedding == "sbert":
                sbert_model_name = st.selectbox(
                    "Model",
                    [
                        "paraphrase-multilingual-MiniLM-L12-v2",  # multilingual (EN + ZH + 50 others)
                        "all-MiniLM-L6-v2",                        # English only, fastest
                        "paraphrase-multilingual-mpnet-base-v2",   # multilingual, highest quality
                    ],
                    key="sbert_model",
                    help="'multilingual-MiniLM' supports Chinese and 50+ languages. 'all-MiniLM-L6-v2' is English-only but fastest.",
                )

        st.divider()
        st.header("Parameters")
        metric = st.radio("Metric", ["L2", "L1", "L∞"], horizontal=True)
        param_mode = st.radio("Mode", ["Fixed Radius (η)", "Fixed Budget (k)"], horizontal=True)
        # Epsilon ranges and defaults are scaled to each metric's natural units.
        # For normalised images (values in [0,1], dim d):
        #   L2 max ≈ √d  |  L1 max ≈ d  |  L∞ max = 1
        is_2d = dataset_choice == "2D Toy Manifold"
        # is_text already defined above in the embedding section
        # Text uses l2-normalised vectors → L2 distances in [0, √2], so η is much smaller than images.
        eta_cfg = {
            "L2": {"min": 0.01, "max": 20.0,  "default_2d": 0.8, "default_hd": 6.0,  "default_text": 0.5},
            "L1": {"min": 0.1,  "max": 500.0, "default_2d": 1.1, "default_hd": 100.0, "default_text": 1.0},
            "L∞": {"min": 0.01, "max": 2.0,   "default_2d": 0.6, "default_hd": 0.5,  "default_text": 0.1},
        }
        cfg = eta_cfg[metric]
        default_eta = cfg["default_text"] if is_text else (cfg["default_2d"] if is_2d else cfg["default_hd"])
        if param_mode == "Fixed Radius (η)":
            eta = st.slider("Radius (η)", cfg["min"], cfg["max"], default_eta)
            k_budget = None
        else:
            k_budget = st.slider("Budget (k)", 1, min(500, n_samples), min(50, n_samples // 4))
            eta = None
        viz_method = st.radio("Visualization", ["PCA", "t-SNE"])
        ball_opacity = st.slider("Ball Opacity", 0.0, 1.0, 0.15, step=0.05)
        st.divider()
        st.header("Training")
        epochs = st.number_input("Epochs", 1, 100, 20)
        lr = st.number_input("Learning Rate", 0.001, 0.1, 0.01)
        run_training = st.button("🚀 Execute Training", width='stretch')

    with st.spinner("Loading & embedding dataset…"):
        vectors, labels, img_shape, sample_data, class_names = load_dataset(
            dataset_choice, n_samples, local_path,
            custom_text=custom_text_input, n_clusters=n_clusters_custom,
            embedding=embedding, sbert_model=sbert_model_name,
        )
    with st.spinner("Computing MFC..."):
        if param_mode == "Fixed Budget (k)":
            mfc_indices, effective_eta = compute_mfc_fixed_k(vectors, k_budget, metric)
            eta = effective_eta
        else:
            mfc_indices = compute_mfc(vectors, eta, metric)
        mfc_vectors = vectors[mfc_indices]
        mfc_labels = labels[mfc_indices]

    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("Manifold Covering Visualization")
        projections, variance = get_projection(vectors, viz_method)
        # Normalise η to an L2-equivalent scale for consistent ball sizes in the plot.
        # L1 ≈ √d · L2  and  L∞ ≈ L2 / √d  for typical high-dim data, so we invert those factors.
        d = vectors.shape[1]
        if metric == "L1":
            eta_viz = eta / np.sqrt(d)
        elif metric == "L∞":
            eta_viz = eta * np.sqrt(d)
        else:
            eta_viz = eta
        if dataset_choice == "2D Toy Manifold":
            projected_radius = eta_viz
        elif viz_method == "PCA":
            std_dev = np.sqrt(variance)
            scale_factor = np.mean(std_dev) / np.sqrt(d)
            projected_radius = eta_viz * scale_factor * 2.5
        else:
            projected_radius = (eta_viz / 15.0) * (np.max(projections) - np.min(projections)) * 0.05

        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=projections[:, 0], y=projections[:, 1], mode='markers',
            marker=dict(size=4, color='#64748b', opacity=0.3), name='Full Manifold (𝒳)',
            customdata=[class_names[l] if l < len(class_names) else f"Label {l}" for l in labels],
            hovertemplate="<b>Class: %{customdata}</b><extra></extra>"))

        shapes = []
        for idx in mfc_indices[:300]:
            x_c, y_c = projections[idx]
            r = projected_radius
            style = dict(line_color=f"rgba(37, 99, 235, {ball_opacity})", fillcolor=f"rgba(37, 99, 235, {ball_opacity / 4:.2f})", layer="below")
            if metric == "L∞":
                shapes.append(dict(type="rect", xref="x", yref="y",
                    x0=x_c - r, y0=y_c - r, x1=x_c + r, y1=y_c + r, **style))
            elif metric == "L1":
                shapes.append(dict(type="path", xref="x", yref="y",
                    path=f"M {x_c},{y_c-r} L {x_c+r},{y_c} L {x_c},{y_c+r} L {x_c-r},{y_c} Z", **style))
            else:
                shapes.append(dict(type="circle", xref="x", yref="y",
                    x0=x_c - r, y0=y_c - r, x1=x_c + r, y1=y_c + r, **style))

        # Coreset trace — label in hover, full preview on click
        fig.add_trace(go.Scatter(
            x=projections[mfc_indices, 0], y=projections[mfc_indices, 1], mode='markers',
            marker=dict(size=8, color='#2563eb', line=dict(width=1.5, color='white')),
            name='MFC Coreset (𝒞)',
            customdata=[class_names[mfc_labels[i]] for i in range(len(mfc_indices))],
            hovertemplate="<b>%{customdata}</b><br><i>Click to preview ↓</i><extra></extra>",
        ))

        coreset_trace_idx = len(fig.data) - 1

        fig.update_layout(shapes=shapes, height=650, template="simple_white",
            xaxis=dict(showgrid=False, zeroline=False),
            yaxis=dict(showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1),
            margin=dict(l=20, r=20, t=20, b=20))

        # Build click-preview payload (same structure as before, no JS needed)
        preview_items = []
        for i in range(len(mfc_indices)):
            label = class_names[mfc_labels[i]]
            if img_shape is None:
                raw = sample_data[mfc_indices[i]].replace('\n', ' ').strip()
                preview_items.append({'type': 'text', 'label': label, 'data': raw})
            elif dataset_choice == "2D Toy Manifold":
                preview_items.append({'type': 'label', 'label': label, 'data': ''})
            else:
                preview_items.append({'type': 'image', 'label': label,
                                      'data': sample_data[mfc_indices[i]]})

        chart_event = st.plotly_chart(
            fig,
            width='stretch',
            on_select="rerun",
            selection_mode="points",
            key="main_chart",
        )

        # Click preview panel — shows below the chart when a coreset point is clicked
        selected_pts = []
        if chart_event and hasattr(chart_event, 'selection') and chart_event.selection:
            selected_pts = list(chart_event.selection.points or [])
        coreset_pts = [pt for pt in selected_pts
                       if pt.get('curve_number') == coreset_trace_idx]
        if coreset_pts:
            pt_idx = coreset_pts[0]['point_index']
            item = preview_items[pt_idx]
            with st.container(border=True):
                st.markdown(f"**{item['label']}**")
                if item['type'] == 'image':
                    st.markdown(
                        f'<img src="data:image/png;base64,{item["data"]}" '
                        f'style="max-width:200px;image-rendering:pixelated;border-radius:4px">',
                        unsafe_allow_html=True,
                    )
                elif item['type'] == 'text':
                    st.markdown(f"> {item['data'][:400]}")

        # Word cloud — only for text datasets, sits directly below the scatter plot
        if img_shape is None and len(mfc_indices) > 0:
            import re
            import matplotlib.pyplot as plt
            from wordcloud import WordCloud, STOPWORDS

            # Find a font that can render CJK glyphs (macOS + common Linux paths)
            def _find_cjk_font():
                candidates = [
                    "/System/Library/Fonts/PingFang.ttc",
                    "/System/Library/Fonts/STHeiti Light.ttc",
                    "/System/Library/Fonts/STHeiti Medium.ttc",
                    "/System/Library/Fonts/Supplemental/Arial Unicode MS.ttf",
                    "/Library/Fonts/Arial Unicode MS.ttf",
                    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
                ]
                for p in candidates:
                    import os as _os
                    if _os.path.exists(p):
                        return p
                return None

            st.subheader("☁️ Coreset Word Cloud")
            palette = ['#2563eb','#f97316','#16a34a','#dc2626',
                       '#7c3aed','#0891b2','#d97706','#be185d','#059669','#1d4ed8']
            for ci, cname in enumerate(class_names):
                cluster_texts = [
                    sample_data[mfc_indices[i]]
                    for i in range(len(mfc_indices))
                    if mfc_labels[i] == ci
                ]
                st.caption(f"**{cname}**")
                if not cluster_texts:
                    st.info("No anchors in this cluster.")
                    continue
                combined = ' '.join(cluster_texts)

                # CJK handling: detect characters, pre-tokenize as bigrams,
                # and select a font that can actually render them
                has_cjk_wc = bool(re.search(r'[一-鿿぀-ゟ゠-ヿ가-힯]', combined))
                if has_cjk_wc:
                    # WordCloud splits on whitespace, so insert spaces between characters.
                    # Bigrams are more semantically meaningful than single characters.
                    chars = [c for c in combined if c.strip()]
                    processed = ' '.join(
                        chars[i] + chars[i + 1]
                        for i in range(len(chars) - 1)
                        if not chars[i].isascii() or not chars[i + 1].isascii()
                    ) or combined
                    cjk_font = _find_cjk_font()
                    font_kwargs = {"font_path": cjk_font} if cjk_font else {}
                else:
                    processed = combined
                    font_kwargs = {}

                hex_color = palette[ci % len(palette)]
                def _make_color_fn(c):
                    return lambda *a, **kw: c
                wc = WordCloud(
                    width=700, height=200,
                    background_color='white',
                    color_func=_make_color_fn(hex_color),
                    stopwords=STOPWORDS if not has_cjk_wc else set(),
                    max_words=60,
                    prefer_horizontal=0.9,
                    **font_kwargs,
                ).generate(processed)
                fig, ax = plt.subplots(figsize=(7, 2))
                ax.imshow(wc, interpolation='bilinear')
                ax.axis('off')
                fig.patch.set_facecolor('white')
                plt.tight_layout(pad=0)
                st.pyplot(fig, width='stretch')
                plt.close(fig)

    with col2:
        st.subheader("Metrics")
        ratio = (len(mfc_indices) / n_samples) * 100
        st.metric("Coreset Size (|𝒞|)", len(mfc_indices))
        st.metric("Reduction Efficiency", f"{100-ratio:.1f}%")
        if param_mode == "Fixed Budget (k)":
            st.metric("Effective Radius (η)", f"{eta:.3f}")
        if dataset_choice != "2D Toy Manifold":
            st.divider()
            st.subheader("Anchor Gallery")
            gallery_cols = st.columns(3)
            for i in range(min(9, len(mfc_indices))):
                with gallery_cols[i % 3]:
                    if img_shape is None:  # text dataset
                        snippet = sample_data[mfc_indices[i]].replace('\n', ' ').strip()[:200]
                        st.caption(f"**{class_names[mfc_labels[i]]}**")
                        st.markdown(f"> {snippet}…")
                    else:
                        if img_shape[2] == 3:  # RGB: stored CHW, display needs HWC
                            img_data = np.transpose(mfc_vectors[i].reshape(3, img_shape[0], img_shape[1]), (1, 2, 0))
                        else:
                            img_data = mfc_vectors[i].reshape(img_shape[0], img_shape[1])
                        st.image(img_data, caption=class_names[mfc_labels[i]], width='stretch')
        st.bar_chart(pd.Series([class_names[l] for l in mfc_labels]).value_counts())

    if run_training:
        st.divider()
        st.subheader("Pytorch Training")
        X_train = torch.tensor(mfc_vectors, dtype=torch.float32)
        y_train = torch.tensor(mfc_labels, dtype=torch.long)
        model = RobustClassifier(input_dim=vectors.shape[1], num_classes=len(class_names))
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        progress = st.progress(0)
        loss_chart = []
        for epoch in range(epochs):
            optimizer.zero_grad()
            loss = criterion(model(X_train), y_train)
            loss.backward()
            optimizer.step()
            loss_chart.append(loss.item())
            progress.progress((epoch + 1) / epochs)
        st.line_chart(loss_chart)

    # ── POT Analysis ─────────────────────────────────────────────────────────
    st.divider()
    st.subheader("⚖️ Pareto Optimality Trade-off (POT) Analysis")
    st.caption("Sweeps a range of coreset configurations, trains a model on each, and highlights the Pareto-optimal frontier across accuracy, robustness, and fairness.")

    pot_c1, pot_c2, pot_c3 = st.columns(3)
    with pot_c1:
        sweep_n   = st.slider("Sweep Points", 3, 10, 5, key="sweep_n")
        pot_epochs = st.number_input("Epochs per Model", 5, 100, 20, key="pot_epochs")
        pot_lr    = st.number_input("LR", 0.001, 0.1, 0.01, key="pot_lr")
    with pot_c2:
        fgsm_eps  = st.slider("FGSM ε (robustness eval)", 0.01, 0.5, 0.1, key="fgsm_eps")
        metric_opts = ["Clean Acc (%)", "Robust Acc (%)", "Worst-class Acc (%)", "Compression (%)"]
        x_axis = st.selectbox("X Axis", metric_opts, index=3, key="x_axis")
    with pot_c3:
        y_axis = st.selectbox("Y Axis", metric_opts, index=0, key="y_axis")

    run_pot = st.button("🔬 Run POT Analysis", width='stretch')

    if run_pot:
        # Build sweep values from current mode / metric config
        if param_mode == "Fixed Budget (k)":
            sweep_vals = np.unique(np.linspace(5, min(200, n_samples // 2), sweep_n).astype(int))
        else:
            sweep_vals = np.linspace(cfg["min"], cfg["max"] * 0.5, sweep_n)  # cfg still valid (same dict, renamed)

        # Hold out 20 % of the loaded data as a test set
        perm = np.random.permutation(len(vectors))
        test_idx = perm[int(0.8 * len(vectors)):]
        X_test = torch.tensor(vectors[test_idx], dtype=torch.float32)
        y_test = torch.tensor(labels[test_idx], dtype=torch.long)
        criterion_pot = nn.CrossEntropyLoss()

        results = []
        progress_bar = st.progress(0, text="Running sweep…")

        for i, val in enumerate(sweep_vals):
            label_str = f"k={int(val)}" if param_mode == "Fixed Budget (k)" else f"η={val:.2g}"
            progress_bar.progress((i) / len(sweep_vals), text=f"Training {label_str}  ({i+1}/{len(sweep_vals)})")

            # Coreset
            if param_mode == "Fixed Budget (k)":
                mfc_idx, _ = compute_mfc_fixed_k(vectors, int(val), metric)
            else:
                mfc_idx = compute_mfc(vectors, float(val), metric)

            X_tr = torch.tensor(vectors[mfc_idx], dtype=torch.float32)
            y_tr = torch.tensor(labels[mfc_idx], dtype=torch.long)

            # Train
            m = RobustClassifier(vectors.shape[1], num_classes=len(class_names))
            opt = optim.Adam(m.parameters(), lr=float(pot_lr))
            m.train()
            for _ in range(int(pot_epochs)):
                opt.zero_grad()
                criterion_pot(m(X_tr), y_tr).backward()
                opt.step()

            # Clean accuracy
            m.eval()
            with torch.no_grad():
                preds = m(X_test).argmax(dim=1)
            clean_acc = (preds == y_test).float().mean().item() * 100

            # Robustness (FGSM)
            X_adv = fgsm_attack(m, X_test, y_test, fgsm_eps, criterion_pot)
            with torch.no_grad():
                rob_preds = m(X_adv).argmax(dim=1)
            rob_acc = (rob_preds == y_test).float().mean().item() * 100

            # Worst-class accuracy (fairness proxy)
            with torch.no_grad():
                all_preds = m(X_test).argmax(dim=1)
            per_class = [
                (all_preds[y_test == c] == y_test[y_test == c]).float().mean().item() * 100
                for c in range(len(class_names)) if (y_test == c).sum() > 0
            ]
            worst_acc = min(per_class)

            compression = (1 - len(mfc_idx) / len(vectors)) * 100
            results.append({
                "Config": label_str,
                "|𝒞|": len(mfc_idx),
                "Compression (%)": round(compression, 1),
                "Clean Acc (%)": round(clean_acc, 1),
                "Robust Acc (%)": round(rob_acc, 1),
                "Worst-class Acc (%)": round(worst_acc, 1),
            })

        # Full-dataset baseline — train once on entire training split, same model/eval
        progress_bar.progress(1.0, text="Training full-dataset baseline…")
        train_idx = perm[:int(0.8 * len(vectors))]
        X_tr_full = torch.tensor(vectors[train_idx], dtype=torch.float32)
        y_tr_full = torch.tensor(labels[train_idx], dtype=torch.long)
        m_full = RobustClassifier(vectors.shape[1], num_classes=len(class_names))
        opt_full = optim.Adam(m_full.parameters(), lr=float(pot_lr))
        m_full.train()
        for _ in range(int(pot_epochs)):
            opt_full.zero_grad()
            criterion_pot(m_full(X_tr_full), y_tr_full).backward()
            opt_full.step()
        m_full.eval()
        with torch.no_grad():
            preds_full = m_full(X_test).argmax(dim=1)
        clean_full = (preds_full == y_test).float().mean().item() * 100
        X_adv_full = fgsm_attack(m_full, X_test, y_test, fgsm_eps, criterion_pot)
        with torch.no_grad():
            rob_preds_full = m_full(X_adv_full).argmax(dim=1)
        rob_full = (rob_preds_full == y_test).float().mean().item() * 100
        with torch.no_grad():
            ap_full = m_full(X_test).argmax(dim=1)
        pc_full = [
            (ap_full[y_test == c] == y_test[y_test == c]).float().mean().item() * 100
            for c in range(len(class_names)) if (y_test == c).sum() > 0
        ]
        st.session_state["pot_full_baseline"] = {
            "Config": "Full Dataset",
            "|𝒞|": len(train_idx),
            "Compression (%)": 0.0,
            "Clean Acc (%)": round(clean_full, 1),
            "Robust Acc (%)": round(rob_full, 1),
            "Worst-class Acc (%)": round(min(pc_full), 1),
        }
        progress_bar.progress(1.0, text="Done!")
        st.session_state["pot_results"] = pd.DataFrame(results)

    if "pot_results" in st.session_state:
        df_pot = st.session_state["pot_results"].copy()

        # Pareto front over all four objectives (higher = better for all)
        scores = df_pot[["Clean Acc (%)", "Robust Acc (%)", "Worst-class Acc (%)", "Compression (%)"]].values
        is_pareto = compute_pareto_front(scores)
        df_pot["Pareto Optimal"] = is_pareto

        # Full-dataset baseline (computed during sweep)
        full_bl = st.session_state.get("pot_full_baseline")

        # Scatter plot
        fig_pot = go.Figure()

        # Full-dataset reference — plotted first so it sits behind Compresso points
        if full_bl and x_axis in full_bl and y_axis in full_bl:
            fig_pot.add_trace(go.Scatter(
                x=[full_bl[x_axis]], y=[full_bl[y_axis]],
                mode="markers+text", text=["Full Dataset"],
                textposition="top center",
                marker=dict(size=12, color="#22c55e", symbol="star",
                            line=dict(width=1, color="#15803d")),
                name="Full Dataset (same model)",
            ))

        non_mask = ~is_pareto
        if non_mask.any():
            fig_pot.add_trace(go.Scatter(
                x=df_pot.loc[non_mask, x_axis], y=df_pot.loc[non_mask, y_axis],
                mode="markers+text", text=df_pot.loc[non_mask, "Config"],
                textposition="top center",
                marker=dict(size=10, color="#64748b"),
                name="Dominated"
            ))
        pareto_df = df_pot[is_pareto].sort_values(x_axis)
        fig_pot.add_trace(go.Scatter(
            x=pareto_df[x_axis], y=pareto_df[y_axis],
            mode="markers+lines+text", text=pareto_df["Config"],
            textposition="top center",
            marker=dict(size=13, color="#f97316", line=dict(width=2, color="white")),
            line=dict(color="#f97316", dash="dash"),
            name="Pareto Optimal"
        ))
        fig_pot.update_layout(
            height=420, template="simple_white",
            xaxis_title=x_axis, yaxis_title=y_axis,
            margin=dict(l=20, r=20, t=20, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_pot, width='stretch')

        if full_bl:
            st.caption("★ Full Dataset: same MLP + FGSM trained on the full 80% training split — directly comparable to coreset configurations.")

        st.dataframe(df_pot.drop(columns=["Pareto Optimal"]), width='stretch')

if __name__ == "__main__": main()
