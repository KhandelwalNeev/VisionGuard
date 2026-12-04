import sys
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from PIL import Image


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SRC_ROOT = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_ROOT))

from inference import VisionGuardInference


DATASET_ROOT = PROJECT_ROOT / "data" / "MVTecAD"

EXPERIMENTS_ROOT = PROJECT_ROOT / "experiments"

RESULTS_ROOT = PROJECT_ROOT / "results"

SUMMARY_ROOT = RESULTS_ROOT / "summaries"

FIGURES_ROOT = RESULTS_ROOT / "figures"

QUALITATIVE_ROOT = RESULTS_ROOT / "qualitative"


CATEGORIES = [
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper"
]

MODEL_ORDER = [
    "WinCLIP 0-shot",
    "WinCLIP 1-shot",
    "WinCLIP 2-shot",
    "WinCLIP 3-shot",
    "WinCLIP 4-shot",
    "WinCLIP 8-shot",
    "PatchCore"
]

ROBUSTNESS_MODEL_ORDER = [
    "WinCLIP 0-shot",
    "WinCLIP 1-shot",
    "WinCLIP 8-shot",
    "PatchCore"
]

LIVE_MODELS = {
    "WinCLIP Zero-Shot": ("WinCLIP", 0),
    "WinCLIP Eight-Shot": ("WinCLIP", 8),
    "PatchCore": ("PatchCore", None)
}

METRIC_NAMES = {
    "Image AUROC": "image_AUROC",
    "Image F1 Score": "image_F1Score",
    "Pixel AUROC": "pixel_AUROC",
    "Pixel F1 Score": "pixel_F1Score"
}

CORRUPTION_ORDER = [
    "gaussian_blur",
    "gaussian_noise",
    "brightness",
    "jpeg"
]


# ==========================================
# STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="VisionGuard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# LOAD CUSTOM CSS
# ==========================================

css_path = Path(__file__).parent / "styles.css"

if css_path.exists():

    st.markdown(
        f"<style>{css_path.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )


# ==========================================
# DATA LOADING
# ==========================================

@st.cache_data
def load_experimental_data():

    winclip = pd.read_csv(
        EXPERIMENTS_ROOT / "winclip_clean_results.csv"
    )

    patchcore = pd.read_csv(
        EXPERIMENTS_ROOT / "patchcore_clean_results.csv"
    )

    robustness = pd.read_csv(
        EXPERIMENTS_ROOT / "robustness_results.csv"
    )

    winclip["model_config"] = (
        "WinCLIP "
        + winclip["k_shot"].astype(int).astype(str)
        + "-shot"
    )

    patchcore["model_config"] = "PatchCore"

    robustness["model_config"] = robustness.apply(
        lambda row: (
            f"WinCLIP {int(row['k_shot'])}-shot"
            if row["model"].lower() == "winclip"
            else "PatchCore"
        ),
        axis=1
    )

    clean = pd.concat(
        [winclip, patchcore],
        ignore_index=True
    )

    return clean, robustness


try:

    clean_df, robustness_df = load_experimental_data()

except Exception as error:

    st.error(
        f"Unable to load experimental results: {error}"
    )

    st.stop()


# ==========================================
# SESSION STATE
# ==========================================

if "inference_engine" not in st.session_state:

    st.session_state.inference_engine = None

if "prediction_result" not in st.session_state:

    st.session_state.prediction_result = None

if "prediction_signature" not in st.session_state:

    st.session_state.prediction_signature = None


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def render_figure(fig):

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


def image_to_bytes(image_array):

    buffer = io.BytesIO()

    Image.fromarray(
        image_array.astype(np.uint8)
    ).save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


def render_footer():

    st.markdown(
        """
        <div class="footer">
        VisionGuard |
        Industrial Visual Anomaly Detection |
        B.Tech CSE (AI & ML) Major Project
        </div>
        """,
        unsafe_allow_html=True
    )


def get_clean_summary():

    return (
        clean_df
        .groupby("model_config")[
            list(METRIC_NAMES.values())
        ]
        .mean()
        .reindex(MODEL_ORDER)
        * 100
    )


def get_inference_engine():

    if st.session_state.inference_engine is None:

        st.session_state.inference_engine = (
            VisionGuardInference()
        )

    return st.session_state.inference_engine


# ==========================================
# PAGE 1: HOME
# ==========================================

def home_page():

    st.markdown(
        """
        <div class="hero-container">
            <div class="hero-title">
                VisionGuard
            </div>
            <div class="hero-subtitle">
                Industrial Visual Anomaly Detection
                and Robustness Evaluation System
            </div>
            <p>
                Zero-shot, few-shot and memory-based
                anomaly detection for industrial
                quality inspection.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    summary = get_clean_summary()

    best_auroc = summary["image_AUROC"].max()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Evaluation Records",
        len(clean_df) + len(robustness_df)
    )

    col2.metric(
        "Product Categories",
        clean_df["category"].nunique()
    )

    col3.metric(
        "Model Configurations",
        clean_df["model_config"].nunique()
    )

    col4.metric(
        "Best Mean Image AUROC",
        f"{best_auroc:.2f}%"
    )

    st.subheader("Project Overview")

    st.write(
        """
        VisionGuard is an industrial visual anomaly
        detection system designed to identify defective
        products and localize anomalous regions using
        pretrained computer vision models.

        The project comparatively evaluates WinCLIP
        and PatchCore under clean and corrupted image
        conditions using the MVTec AD dataset.
        """
    )

    left, right = st.columns(2)

    with left:

        st.subheader("WinCLIP")

        st.write(
            """
            - Vision-language anomaly detection
            - Zero-shot and few-shot configurations
            - Limited category-specific reference data
            - Image-level and pixel-level predictions
            """
        )

    with right:

        st.subheader("PatchCore")

        st.write(
            """
            - Memory-based anomaly detection
            - Pretrained CNN feature extraction
            - Normal patch feature memory bank
            - Nearest-neighbor anomaly scoring
            """
        )

    st.divider()

    st.subheader("Overall Clean-Image Performance")

    fig, ax = plt.subplots(figsize=(13, 5))

    summary.plot(
        kind="bar",
        ax=ax,
        colormap="viridis",
        width=0.8
    )

    ax.set_ylabel("Performance (%)")
    ax.set_xlabel("Model Configuration")
    ax.set_ylim(0, 110)

    plt.xticks(rotation=25, ha="right")

    render_figure(fig)

    st.subheader("Experimental Scope")

    st.dataframe(
        pd.DataFrame({
            "Experiment": [
                "WinCLIP Clean Benchmark",
                "PatchCore Clean Benchmark",
                "Robustness Evaluation"
            ],
            "Evaluation Records": [
                len(
                    clean_df[
                        clean_df["model_config"] != "PatchCore"
                    ]
                ),
                len(
                    clean_df[
                        clean_df["model_config"] == "PatchCore"
                    ]
                ),
                len(robustness_df)
            ]
        }),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Evaluation records include repeated clean "
        "controls in the robustness experiments."
    )


# ==========================================
# PAGE 2: LIVE DEFECT DETECTION
# ==========================================

def detection_page():

    st.title("Industrial Defect Detection")

    st.write(
        "Upload a product image to generate an anomaly "
        "prediction, localization heatmap and defect mask."
    )

    if not torch.cuda.is_available():

        st.error(
            "CUDA GPU is unavailable. The current "
            "inference backend requires a CUDA GPU."
        )

        return

    col1, col2 = st.columns(2)

    with col1:

        category = st.selectbox(
            "Product Category",
            CATEGORIES,
            format_func=lambda value: (
                value.replace("_", " ").title()
            )
        )

    with col2:

        model_choice = st.selectbox(
            "Anomaly Detection Model",
            list(LIVE_MODELS.keys())
        )

    model_name, k_shot = LIVE_MODELS[model_choice]

    if model_name == "PatchCore":

        st.info(
            "PatchCore constructs a normal feature "
            "memory bank during its first initialization."
        )

        if category == "hazelnut":

            st.warning(
                "Hazelnut required a particularly long "
                "PatchCore setup during benchmarking. "
                "Use Bottle for a faster demonstration."
            )

    category_path = DATASET_ROOT / category

    if not category_path.exists():

        st.error(
            f"Required dataset category is missing: "
            f"{category_path}"
        )

        return

    input_source = st.radio(
        "Image Source",
        [
            "Upload Image",
            "Use Dataset Sample"
        ],
        horizontal=True
    )

    image = None

    signature = None

    if input_source == "Upload Image":

        uploaded_file = st.file_uploader(
            "Upload a product image",
            type=["png", "jpg", "jpeg"]
        )

        if uploaded_file is not None:

            try:

                import hashlib

                file_bytes = uploaded_file.getvalue()

                image = Image.open(
                    io.BytesIO(file_bytes)
                ).convert("RGB")

                signature = hashlib.sha256(
                    file_bytes
                ).hexdigest()

            except Exception as error:

                st.error(
                    f"Unable to read image: {error}"
                )

                return

    else:

        test_root = category_path / "test"

        sample_paths = sorted(
            test_root.glob("*/*.png")
        )

        if not sample_paths:

            st.warning("No test images found.")

            return

        sample_path = st.selectbox(
            "Select Dataset Sample",
            sample_paths,
            format_func=lambda path: (
                f"{path.parent.name} / {path.name}"
            )
        )

        with Image.open(sample_path) as sample:

            image = sample.convert("RGB")

        signature = str(sample_path)

        st.caption(
            "Dataset sample mode is intended for "
            "demonstration, not independent benchmarking."
        )

    if image is None:

        st.info(
            "Upload an image or select a dataset sample "
            "to begin."
        )

        return

    current_signature = (
        category,
        model_choice,
        signature
    )

    st.image(
        image,
        caption="Input Product Image",
        width=350
    )

    if st.button(
        "Run Defect Detection",
        type="primary",
        use_container_width=True
    ):

        st.session_state.prediction_result = None

        st.session_state.prediction_signature = None

        try:

            engine = get_inference_engine()

            with st.spinner(
                "Preparing and calibrating model..."
            ):

                engine.initialize_model(
                    model_name=model_name,
                    category=category,
                    k_shot=k_shot
                )

            with st.spinner(
                "Analyzing image and generating heatmap..."
            ):

                result = engine.predict(image)

            st.session_state.prediction_result = result

            st.session_state.prediction_signature = (
                current_signature
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

            return

    result = st.session_state.prediction_result

    if (
        result is None
        or st.session_state.prediction_signature
        != current_signature
    ):

        return

    st.divider()

    st.subheader("Detection Results")

    if result["predicted_label"] == 1:

        st.error("DEFECTIVE PRODUCT DETECTED")

    else:

        st.success("NORMAL PRODUCT DETECTED")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Anomaly Score",
        f"{result['anomaly_score']:.4f}"
    )

    col2.metric(
        "Prediction Time",
        f"{result['prediction_seconds']:.3f} s"
    )

    col3.metric(
        "Model Setup Time",
        f"{result['setup_seconds']:.2f} s"
    )

    st.caption(
        "Anomaly scores are normalized model scores, "
        "not calibrated defect probabilities."
    )

    st.subheader("Defect Localization")

    opacity = st.slider(
        "Heatmap Opacity",
        min_value=0.0,
        max_value=1.0,
        value=0.45,
        step=0.05
    )

    overlay = (
        (1 - opacity)
        * result["original_image"].astype(np.float32)
        + opacity
        * result["heatmap"].astype(np.float32)
    )

    overlay = np.clip(
        overlay,
        0,
        255
    ).astype(np.uint8)

    col1, col2, col3, col4 = st.columns(4)

    col1.image(
        result["original_image"],
        caption="Original Image",
        use_container_width=True
    )

    col2.image(
        result["heatmap"],
        caption="Anomaly Heatmap",
        use_container_width=True
    )

    col3.image(
        overlay,
        caption="Defect Overlay",
        use_container_width=True
    )

    if result["predicted_mask"] is not None:

        mask = (
            result["predicted_mask"] * 255
        ).astype(np.uint8)

        col4.image(
            mask,
            caption="Predicted Defect Mask",
            use_container_width=True
        )

    else:

        col4.info("Mask unavailable.")

    st.download_button(
        "Download Defect Overlay",
        data=image_to_bytes(overlay),
        file_name="visionguard_overlay.png",
        mime="image/png"
    )

    st.warning(
        "This is a research prototype. Predictions "
        "should not replace validated industrial "
        "quality-control procedures."
    )


# ==========================================
# PAGE 3: MODEL ANALYTICS
# ==========================================

def analytics_page():

    st.title("Model Performance Analytics")

    st.write(
        "Comparative evaluation across all 15 "
        "MVTec AD product categories."
    )

    metric_name = st.selectbox(
        "Evaluation Metric",
        list(METRIC_NAMES.keys())
    )

    metric = METRIC_NAMES[metric_name]

    summary = get_clean_summary()

    st.subheader("Overall Model Performance")

    st.dataframe(
        summary.round(2),
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    summary[metric].plot(
        kind="bar",
        ax=ax,
        color="steelblue"
    )

    ax.set_ylabel("Performance (%)")
    ax.set_ylim(0, 110)

    ax.set_title(metric_name)

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.2f",
            padding=3
        )

    plt.xticks(rotation=25, ha="right")

    render_figure(fig)

    st.subheader("Category-wise Performance Heatmap")

    heatmap_data = (
        clean_df.pivot(
            index="category",
            columns="model_config",
            values=metric
        )
        .reindex(columns=MODEL_ORDER)
        * 100
    )

    fig, ax = plt.subplots(figsize=(13, 8))

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        ax=ax
    )

    plt.xticks(rotation=25, ha="right")

    render_figure(fig)

    st.subheader("Impact of Normal Reference Images")

    shot_data = (
        clean_df[
            clean_df["model_config"] != "PatchCore"
        ]
        .groupby("k_shot")[
            list(METRIC_NAMES.values())
        ]
        .mean()
        * 100
    )

    fig, ax = plt.subplots(figsize=(11, 5))

    for name, column in METRIC_NAMES.items():

        ax.plot(
            shot_data.index,
            shot_data[column],
            marker="o",
            linewidth=2,
            label=name
        )

    ax.set_xlabel("Number of Reference Images")
    ax.set_ylabel("Performance (%)")

    ax.set_xticks([0, 1, 2, 3, 4, 8])

    ax.legend()
    ax.grid(alpha=0.3)

    render_figure(fig)

    reference_path = (
        SUMMARY_ROOT / "reference_efficiency.csv"
    )

    if reference_path.exists():

        st.subheader("Reference Data Efficiency")

        reference_df = pd.read_csv(reference_path)

        st.dataframe(
            reference_df,
            use_container_width=True,
            hide_index=True
        )

    st.download_button(
        "Download Clean Experimental Results",
        data=clean_df.to_csv(index=False),
        file_name="visionguard_clean_results.csv",
        mime="text/csv"
    )


# ==========================================
# PAGE 4: ROBUSTNESS ANALYSIS
# ==========================================

def robustness_page():

    st.title("Model Robustness Analysis")

    st.write(
        "Performance under Gaussian blur, Gaussian "
        "noise, brightness reduction and JPEG compression."
    )

    metric_name = st.selectbox(
        "Robustness Evaluation Metric",
        list(METRIC_NAMES.keys())
    )

    metric = METRIC_NAMES[metric_name]

    corrupted = robustness_df[
        robustness_df["corruption"] != "clean"
    ]

    clean_controls = robustness_df[
        robustness_df["corruption"] == "clean"
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Robustness Records",
        len(robustness_df)
    )

    col2.metric(
        "Corrupted Evaluations",
        len(corrupted)
    )

    col3.metric(
        "Evaluated Categories",
        robustness_df["category"].nunique()
    )

    st.subheader("Corruption-wise Performance")

    comparison = (
        corrupted
        .groupby([
            "corruption",
            "model_config"
        ])[metric]
        .mean()
        .unstack()
        .reindex(
            index=CORRUPTION_ORDER,
            columns=ROBUSTNESS_MODEL_ORDER
        )
        * 100
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    comparison.plot(
        kind="bar",
        ax=ax,
        colormap="viridis"
    )

    ax.set_ylabel("Performance (%)")
    ax.set_ylim(0, 110)

    plt.xticks(rotation=0)

    render_figure(fig)

    st.subheader("Corruption Severity Analysis")

    selected_corruption = st.selectbox(
        "Corruption Type",
        CORRUPTION_ORDER,
        format_func=lambda value: (
            value.replace("_", " ").title()
        )
    )

    severity_data = robustness_df[
        robustness_df["corruption"].isin([
            "clean",
            selected_corruption
        ])
    ]

    severity_data = (
        severity_data
        .groupby([
            "severity",
            "model_config"
        ])[metric]
        .mean()
        .unstack()
        .reindex(
            columns=ROBUSTNESS_MODEL_ORDER
        )
        * 100
    )

    fig, ax = plt.subplots(figsize=(11, 5))

    severity_data.plot(
        ax=ax,
        marker="o",
        linewidth=2
    )

    ax.set_xticks([0, 1, 2, 3])

    ax.set_xticklabels([
        "Clean",
        "Mild",
        "Moderate",
        "Severe"
    ])

    ax.set_ylabel("Performance (%)")
    ax.grid(alpha=0.3)

    render_figure(fig)

    st.subheader("Performance Degradation Heatmap")

    baseline = clean_controls[
        ["category", "model_config", metric]
    ].rename(
        columns={metric: "clean_baseline"}
    )

    degradation = corrupted.merge(
        baseline,
        on=["category", "model_config"],
        validate="many_to_one"
    )

    degradation["performance_drop"] = (
        degradation["clean_baseline"]
        - degradation[metric]
    ) * 100

    degradation_matrix = (
        degradation
        .groupby([
            "corruption",
            "severity",
            "model_config"
        ])["performance_drop"]
        .mean()
        .unstack()
        .reindex(
            columns=ROBUSTNESS_MODEL_ORDER
        )
    )

    degradation_matrix.index = [
        f"{name.replace('_', ' ').title()} - {severity}"
        for name, severity
        in degradation_matrix.index
    ]

    fig, ax = plt.subplots(figsize=(11, 7))

    sns.heatmap(
        degradation_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn_r",
        center=0,
        linewidths=0.5,
        ax=ax
    )

    render_figure(fig)

    st.caption(
        "Positive values represent performance loss "
        "in percentage points relative to clean controls."
    )

    st.download_button(
        "Download Robustness Results",
        data=robustness_df.to_csv(index=False),
        file_name="visionguard_robustness_results.csv",
        mime="text/csv"
    )


# ==========================================
# PAGE 5: QUALITATIVE MODEL COMPARISON
# ==========================================

def comparison_page():

    st.title("Qualitative Model Comparison")

    st.write(
        "Compare actual anomaly localization results "
        "from WinCLIP zero-shot, WinCLIP eight-shot "
        "and PatchCore."
    )

    available_categories = sorted([
        path.name
        for path in QUALITATIVE_ROOT.iterdir()
        if path.is_dir()
        and (path / "comparisons").exists()
    ]) if QUALITATIVE_ROOT.exists() else []

    if not available_categories:

        st.warning(
            "No qualitative comparisons available."
        )

        return

    category = st.selectbox(
        "Comparison Category",
        available_categories
    )

    comparison_root = (
        QUALITATIVE_ROOT
        / category
        / "comparisons"
    )

    comparison_images = sorted(
        comparison_root.glob("comparison_*.png")
    )

    if comparison_images:

        selected_image = st.selectbox(
            "Select Comparison Image",
            comparison_images,
            format_func=lambda path: (
                path.stem
                .replace("comparison_", "")
                .replace("_", " ")
                .title()
            )
        )

        st.image(
            str(selected_image),
            use_container_width=True
        )

        st.download_button(
            "Download Comparison Figure",
            data=selected_image.read_bytes(),
            file_name=selected_image.name,
            mime="image/png"
        )

    summary_path = (
        comparison_root / "comparison_summary.csv"
    )

    if summary_path.exists():

        st.subheader("Qualitative Prediction Summary")

        st.dataframe(
            pd.read_csv(summary_path),
            use_container_width=True,
            hide_index=True
        )

    score_path = (
        comparison_root / "image_score_comparison.csv"
    )

    if score_path.exists():

        st.subheader("Image-wise Anomaly Scores")

        st.dataframe(
            pd.read_csv(score_path),
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "These selected samples illustrate model "
        "behavior and are not a substitute for the "
        "full quantitative benchmark."
    )


# ==========================================
# PAGE 6: ABOUT PROJECT
# ==========================================

def about_page():

    st.title("About VisionGuard")

    st.subheader("Problem Statement")

    st.write(
        """
        Conventional industrial quality inspection
        systems may require large amounts of labeled
        defective data. However, defective samples
        are often rare and new defect types may
        emerge during manufacturing.

        VisionGuard investigates visual anomaly
        detection approaches that can operate with
        limited category-specific normal reference data.
        """
    )

    st.subheader("Project Objectives")

    st.markdown(
        """
        - Compare zero-shot, few-shot and memory-based
          anomaly detection.
        - Evaluate image-level and pixel-level performance.
        - Analyze reference data requirements.
        - Evaluate robustness under image corruptions.
        - Compare computational resource requirements.
        - Provide interactive defect localization.
        """
    )

    st.subheader("System Workflow")

    st.code(
        """
Input Product Image
        |
Image Preprocessing
        |
WinCLIP / PatchCore
        |
Anomaly Score and Spatial Anomaly Map
        |
Calibrated Prediction and Segmentation
        |
Heatmap Overlay and Defect Localization
        """,
        language="text"
    )

    st.subheader("Technology Stack")

    st.dataframe(
        pd.DataFrame({
            "Technology": [
                "Python",
                "PyTorch",
                "PyTorch Lightning",
                "Anomalib",
                "WinCLIP",
                "PatchCore",
                "Pandas and NumPy",
                "Matplotlib and Seaborn",
                "Streamlit",
                "MVTec AD"
            ],
            "Purpose": [
                "Core programming language",
                "Deep learning framework",
                "Model execution and evaluation",
                "Anomaly detection framework",
                "Vision-language anomaly detection",
                "Memory-based anomaly detection",
                "Experimental data analysis",
                "Statistical visualization",
                "Interactive application",
                "Industrial anomaly dataset"
            ]
        }),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Experimental Methodology")

    st.markdown(
        """
        - Independent validation and test splits.
        - Fixed experimental random seed.
        - Validation-based threshold calibration.
        - Clean and corrupted test image evaluation.
        - Image-level and pixel-level AUROC and F1.
        - Runtime and allocated GPU memory monitoring.
        - Category-level macro-average comparisons.
        """
    )

    st.subheader("Project Limitations")

    st.markdown(
        """
        - Evaluated on the MVTec AD benchmark.
        - Robustness experiments cover six categories.
        - Experiments use a single random seed.
        - Qualitative comparisons currently cover Bottle.
        - Live inference requires category-specific
          preparation and calibration.
        - Current backend requires a CUDA GPU.
        - Results may not generalize to unseen industrial
          environments.
        - Existing pretrained architectures are used;
          no novel model architecture is claimed.
        """
    )

    st.subheader("Research References")

    st.markdown(
        """
        - [MVTec AD Dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad)
        - [WinCLIP Research Paper](https://arxiv.org/abs/2303.14814)
        - [PatchCore Research Paper](https://arxiv.org/abs/2106.08265)
        - [CLIP Research Paper](https://arxiv.org/abs/2103.00020)
        - [Anomalib Documentation](https://anomalib.readthedocs.io/)
        """
    )


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.title("VisionGuard")

    st.caption(
        "Industrial Visual Anomaly Detection"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Defect Detection",
            "Model Analytics",
            "Robustness Analysis",
            "Model Comparison",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.subheader("System Status")

    if torch.cuda.is_available():

        st.success("CUDA GPU Available")

        st.caption(
            torch.cuda.get_device_name(0)
        )

    else:

        st.warning("CUDA GPU Unavailable")

    engine = st.session_state.inference_engine

    if (
        engine is not None
        and engine.active_config is not None
    ):

        st.caption("Active Model")

        st.write(
            str(engine.active_config)
        )

    if st.button(
        "Release Model Memory",
        use_container_width=True
    ):

        if engine is not None:

            engine.release_model()

        st.session_state.inference_engine = None

        st.session_state.prediction_result = None

        st.session_state.prediction_signature = None

        st.rerun()

    st.caption("VisionGuard v1.0")


# ==========================================
# PAGE ROUTING
# ==========================================

PAGES = {
    "Home": home_page,
    "Defect Detection": detection_page,
    "Model Analytics": analytics_page,
    "Robustness Analysis": robustness_page,
    "Model Comparison": comparison_page,
    "About Project": about_page
}

PAGES[page]()

render_footer()
