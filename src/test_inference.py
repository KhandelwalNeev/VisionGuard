from pathlib import Path

import matplotlib.pyplot as plt

from inference import VisionGuardInference

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    PROJECT_ROOT / "data" / "MVTecAD"
)

OUTPUT_ROOT = (
    PROJECT_ROOT / "results" / "inference"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

def main():

    inference = VisionGuardInference()

    try:

        setup_time = inference.initialize_model(
            model_name="WinCLIP",
            category="bottle",
            k_shot=0
        )

        print(
            f"\nSetup time: {setup_time:.2f} seconds"
        )

        image_paths = [

            DATASET_ROOT
            / "bottle"
            / "test"
            / "broken_large"
            / "000.png",

            DATASET_ROOT
            / "bottle"
            / "test"
            / "good"
            / "011.png"

        ]

        for image_path in image_paths:

            assert image_path.exists(), (
                f"Missing image: {image_path}"
            )

            result = inference.predict(
                image_path
            )

            print("\n" + "=" * 50)

            print("Image:", image_path.name)

            print(
                "Actual type:",
                image_path.parent.name
            )

            print(
                "Prediction:",
                result["prediction"]
            )

            print(
                "Anomaly score:",
                round(result["anomaly_score"], 4)
            )

            print(
                "Prediction time:",
                round(
                    result["prediction_seconds"],
                    4
                ),
                "seconds"
            )

            fig, axes = plt.subplots(
                1, 4,
                figsize=(16, 5)
            )

            axes[0].imshow(
                result["original_image"]
            )

            axes[0].set_title("Original Image")

            axes[1].imshow(
                result["heatmap"]
            )

            axes[1].set_title("Anomaly Heatmap")

            axes[2].imshow(
                result["overlay"]
            )

            axes[2].set_title("Defect Overlay")

            if result["predicted_mask"] is not None:

                axes[3].imshow(
                    result["predicted_mask"],
                    cmap="gray",
                    vmin=0,
                    vmax=1
                )

            axes[3].set_title("Predicted Mask")

            for ax in axes:

                ax.axis("off")

            fig.suptitle(
                f"Prediction: {result['prediction']} | "
                f"Score: {result['anomaly_score']:.4f}",
                fontsize=15
            )

            fig.tight_layout()

            output_path = (
                OUTPUT_ROOT
                / (
                    f"test_{image_path.parent.name}_"
                    f"{image_path.stem}.png"
                )
            )

            fig.savefig(
                output_path,
                dpi=150,
                bbox_inches="tight"
            )

            plt.close(fig)

            print("Saved:", output_path)

    finally:

        inference.release_model()

    print("\nInference pipeline test completed.")

if __name__ == "__main__":

    main()