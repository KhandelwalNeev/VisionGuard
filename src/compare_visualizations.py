from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image


# Project configuration

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_ROOT = (
    PROJECT_ROOT / "results" / "qualitative"
)

CATEGORY = "bottle"

CATEGORY_ROOT = RESULTS_ROOT / CATEGORY

COMPARISON_ROOT = CATEGORY_ROOT / "comparisons"

COMPARISON_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_CONFIGS = [
    "WinCLIP_0_shot",
    "WinCLIP_8_shot",
    "PatchCore"
]


# Load consolidated prediction results

def load_predictions():

    csv_path = (
        CATEGORY_ROOT / "qualitative_results.csv"
    )

    assert csv_path.exists(), (
        f"Missing file: {csv_path}"
    )

    df = pd.read_csv(csv_path)

    assert not df.duplicated(
        subset=["model_config", "image_path"]
    ).any(), "Duplicate predictions found."

    print("\nLoaded predictions:", len(df))

    display_columns = [
        "model_config",
        "defect_type",
        "actual_label",
        "predicted_label",
        "anomaly_score",
        "correct_prediction"
    ]

    print(
        df[display_columns].to_string(
            index=False
        )
    )

    return df


# Verify that all models predicted the same images

def verify_samples(df):

    expected_images = None

    for config in MODEL_CONFIGS:

        model_df = df[
            df["model_config"] == config
        ]

        image_paths = set(
            model_df["image_path"]
        )

        assert image_paths, (
            f"No predictions for {config}"
        )

        if expected_images is None:

            expected_images = image_paths

        else:

            assert image_paths == expected_images, (
                f"Image mismatch for {config}"
            )

    print(
        "\nAll models evaluated the same images."
    )

    return sorted(expected_images)


# Generate side-by-side model comparison

def create_comparison(df, image_path):

    fig, axes = plt.subplots(
        len(MODEL_CONFIGS),
        1,
        figsize=(20, 14)
    )

    for ax, config in zip(
        axes,
        MODEL_CONFIGS
    ):

        model_row = df[
            (df["model_config"] == config)
            & (df["image_path"] == image_path)
        ].iloc[0]

        figure_path = (
            PROJECT_ROOT
            / model_row["figure_path"]
        )

        assert figure_path.exists(), (
            f"Missing visualization: {figure_path}"
        )

        with Image.open(figure_path) as image:

            ax.imshow(
                image.convert("RGB")
            )

        ax.axis("off")

    sample_path = Path(image_path)

    defect_type = sample_path.parent.name

    image_name = sample_path.stem

    fig.suptitle(
        f"VisionGuard — Comparative Anomaly Localization\n"
        f"Category: {CATEGORY.title()} | "
        f"Defect: {defect_type.replace('_', ' ').title()} | "
        f"Sample: {image_name}",
        fontsize=18,
        fontweight="bold"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    output_path = (
        COMPARISON_ROOT
        / f"comparison_{defect_type}_{image_name}.png"
    )

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(
        f"Saved comparison: {output_path.name}"
    )


# Create numerical comparison table

def create_summary(df):

    summary = (
        df.groupby("model_config")
        .agg(
            total_samples=(
                "image_path", "count"
            ),
            correct_predictions=(
                "correct_prediction", "sum"
            ),
            mean_anomaly_score=(
                "anomaly_score", "mean"
            )
        )
        .reindex(MODEL_CONFIGS)
    )

    summary["sample_accuracy_percent"] = (
        summary["correct_predictions"]
        / summary["total_samples"]
        * 100
    )

    print("\nQUALITATIVE PREDICTION SUMMARY")

    print(
        summary.round(4).to_string()
    )

    summary.to_csv(
        COMPARISON_ROOT
        / "comparison_summary.csv"
    )

    # Image-wise anomaly scores

    score_comparison = df.pivot(
        index=["defect_type", "image_path"],
        columns="model_config",
        values="anomaly_score"
    ).reindex(
        columns=MODEL_CONFIGS
    )

    score_comparison.to_csv(
        COMPARISON_ROOT
        / "image_score_comparison.csv"
    )

    print("\nImage-wise anomaly scores:")

    print(
        score_comparison.round(4).to_string()
    )


# Main execution

def main():

    print("=" * 60)

    print("VISIONGUARD MODEL COMPARISON")

    print("=" * 60)

    df = load_predictions()

    image_paths = verify_samples(df)

    for image_path in image_paths:

        create_comparison(
            df,
            image_path
        )

    create_summary(df)

    print("\n" + "=" * 60)

    print("COMPARATIVE VISUALIZATION COMPLETED")

    print("=" * 60)

    print(
        "Total comparison figures:",
        len(image_paths)
    )

    print(
        "Results saved at:",
        COMPARISON_ROOT
    )


if __name__ == "__main__":

    main()
