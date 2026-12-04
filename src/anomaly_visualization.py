import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from PIL import Image
from torch.utils.data import DataLoader, Subset

from lightning.pytorch import Trainer, seed_everything

from anomalib.data import MVTecAD
from anomalib.models import WinClip, Patchcore


# Project paths

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = PROJECT_ROOT / "data" / "MVTecAD"

RESULTS_ROOT = PROJECT_ROOT / "results" / "qualitative"

RESULTS_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# Experimental configurations

SEED = 42

VAL_SPLIT_RATIO = 0.3

CORESET_RATIO = 0.1

BACKBONE = "wide_resnet50_2"

CATEGORY = "bottle"

MODEL_CONFIGS = [
    ("WinCLIP", 0),
    ("WinCLIP", 8),
    ("PatchCore", None)
]

SAMPLES_PER_DEFECT_TYPE = 1

NORMAL_SAMPLES = 2

DEVICE = "gpu"

def clear_gpu_memory():

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

        torch.cuda.synchronize()


def print_gpu_memory(stage):

    if not torch.cuda.is_available():

        return

    allocated = (
        torch.cuda.memory_allocated()
        / 1024**2
    )

    reserved = (
        torch.cuda.memory_reserved()
        / 1024**2
    )

    print(f"\nGPU Memory — {stage}")

    print(
        f"Allocated: {allocated:.2f} MB"
    )

    print(
        f"Reserved: {reserved:.2f} MB"
    )

def create_datamodule(category):

    datamodule = MVTecAD(
        root=DATASET_ROOT,
        category=category,
        train_batch_size=1,
        eval_batch_size=1,
        num_workers=0,
        test_split_mode="from_dir",
        val_split_mode="from_test",
        val_split_ratio=VAL_SPLIT_RATIO,
        seed=SEED
    )

    datamodule.setup(stage="fit")

    val_paths = set(
        datamodule.val_data.samples[
            "image_path"
        ].astype(str)
    )

    test_paths = set(
        datamodule.test_data.samples[
            "image_path"
        ].astype(str)
    )

    assert not val_paths.intersection(
        test_paths
    ), "Validation and test overlap detected."

    print(f"\nCategory: {category}")

    print(
        "Training images:",
        len(datamodule.train_data)
    )

    print(
        "Validation images:",
        len(datamodule.val_data)
    )

    print(
        "Test images:",
        len(datamodule.test_data)
    )

    return datamodule

def select_test_samples(datamodule):

    samples = (
        datamodule.test_data.samples
        .copy()
        .reset_index(drop=True)
    )

    samples["defect_type"] = (
        samples["image_path"]
        .apply(
            lambda path: Path(path).parent.name
        )
    )

    selected_indices = []

    for defect_type, group in samples.groupby(
        "defect_type"
    ):

        if defect_type == "good":

            sample_count = NORMAL_SAMPLES

        else:

            sample_count = SAMPLES_PER_DEFECT_TYPE

        selected = group.sample(
            n=min(sample_count, len(group)),
            random_state=SEED
        )

        selected_indices.extend(
            selected.index.tolist()
        )

    selected_indices = sorted(
        selected_indices
    )

    selected_samples = samples.iloc[
        selected_indices
    ]

    print("\nSelected test samples:")

    print(
        selected_samples[
            [
                "image_path",
                "defect_type"
            ]
        ].to_string(index=False)
    )

    return selected_indices

def create_model(
    model_name,
    category,
    k_shot=None
):

    if model_name == "WinCLIP":

        model = WinClip(
            class_name=category,
            k_shot=k_shot,
            visualizer=False
        )

    elif model_name == "PatchCore":

        model = Patchcore(
            backbone=BACKBONE,
            layers=[
                "layer2",
                "layer3"
            ],
            coreset_sampling_ratio=CORESET_RATIO,
            visualizer=False
        )

    else:

        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    return model

def create_trainer(model, output_dir):

    trainer_args = dict(
        model.trainer_arguments
    )

    trainer_args.update({

        "accelerator": DEVICE,

        "devices": 1,

        "max_epochs": 1,

        "logger": False,

        "enable_checkpointing": False,

        "enable_model_summary": False,

        "num_sanity_val_steps": 0,

        "default_root_dir": str(output_dir)

    })

    trainer = Trainer(
        **trainer_args
    )

    return trainer

def prepare_model(
    model,
    trainer,
    datamodule,
    model_name
):

    print("\nPreparing model...")

    start_time = time.perf_counter()

    if model_name == "PatchCore":

        print(
            "Constructing PatchCore memory bank..."
        )

        trainer.fit(
            model=model,
            datamodule=datamodule
        )

    print(
        "Calibrating model using validation data..."
    )

    trainer.validate(
        model=model,
        datamodule=datamodule
    )

    if torch.cuda.is_available():

        torch.cuda.synchronize()

    setup_time = (
        time.perf_counter()
        - start_time
    )

    print(
        f"Model setup completed in "
        f"{setup_time:.2f} seconds."
    )

    return setup_time

def create_prediction_loader(
    datamodule,
    selected_indices
):

    original_loader = (
        datamodule.test_dataloader()
    )

    selected_dataset = Subset(
        original_loader.dataset,
        selected_indices
    )

    prediction_loader = DataLoader(
        selected_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=original_loader.collate_fn
    )

    return prediction_loader

def to_numpy(value):

    if value is None:

        return None

    if isinstance(value, torch.Tensor):

        return (
            value.detach()
            .cpu()
            .numpy()
        )

    return np.asarray(value)


def to_scalar(value):

    if value is None:

        return None

    return to_numpy(
        value
    ).reshape(-1)[0].item()


def resize_map(
    anomaly_map,
    height,
    width,
    binary=False
):

    anomaly_map = np.squeeze(
        to_numpy(anomaly_map)
    )

    if anomaly_map.ndim != 2:

        raise ValueError(
            f"Unexpected map shape: "
            f"{anomaly_map.shape}"
        )

    tensor = torch.as_tensor(
        anomaly_map,
        dtype=torch.float32
    )

    tensor = tensor.unsqueeze(0).unsqueeze(0)

    if binary:

        resized = torch.nn.functional.interpolate(
            tensor,
            size=(height, width),
            mode="nearest"
        )

    else:

        resized = torch.nn.functional.interpolate(
            tensor,
            size=(height, width),
            mode="bilinear",
            align_corners=False
        )

    return resized.squeeze().numpy()

def load_original_image(image_path):

    with Image.open(image_path) as image:

        return np.array(
            image.convert("RGB")
        )


def load_ground_truth(
    image_path,
    category,
    height,
    width
):

    image_path = Path(image_path)

    defect_type = image_path.parent.name

    if defect_type == "good":

        return np.zeros(
            (height, width),
            dtype=np.uint8
        )

    mask_path = (
        DATASET_ROOT
        / category
        / "ground_truth"
        / defect_type
        / f"{image_path.stem}_mask.png"
    )

    if not mask_path.exists():

        raise FileNotFoundError(
            f"Ground-truth mask missing: "
            f"{mask_path}"
        )

    with Image.open(mask_path) as mask:

        mask = mask.convert("L")

        mask = mask.resize(
            (width, height),
            Image.Resampling.NEAREST
        )

        mask = np.array(mask)

    return (
        mask > 0
    ).astype(np.uint8)

def create_heatmap_overlay(
    original_image,
    anomaly_map,
    alpha=0.45
):

    anomaly_map = np.clip(
        anomaly_map,
        0,
        1
    )

    colormap = plt.get_cmap("jet")

    colored_heatmap = colormap(
        anomaly_map
    )[:, :, :3]

    colored_heatmap = (
        colored_heatmap * 255
    ).astype(np.uint8)

    overlay = (
        (1 - alpha)
        * original_image.astype(np.float32)

        + alpha
        * colored_heatmap.astype(np.float32)
    )

    overlay = np.clip(
        overlay,
        0,
        255
    ).astype(np.uint8)

    return colored_heatmap, overlay


def save_visualization(
    original_image,
    ground_truth,
    anomaly_map,
    overlay,
    predicted_mask,
    image_path,
    model_config,
    predicted_label,
    predicted_score,
    output_dir
):

    fig, axes = plt.subplots(
        1,
        5,
        figsize=(20, 5)
    )

    axes[0].imshow(original_image)

    axes[0].set_title(
        "Original Image"
    )

    axes[1].imshow(
        ground_truth,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[1].set_title(
        "Ground Truth"
    )

    heatmap = axes[2].imshow(
        anomaly_map,
        cmap="jet",
        vmin=0,
        vmax=1
    )

    axes[2].set_title(
        "Anomaly Map"
    )

    fig.colorbar(
        heatmap,
        ax=axes[2],
        fraction=0.046,
        pad=0.04
    )

    axes[3].imshow(overlay)

    axes[3].set_title(
        "Heatmap Overlay"
    )

    if predicted_mask is not None:

        axes[4].imshow(
            predicted_mask,
            cmap="gray",
            vmin=0,
            vmax=1
        )

    else:

        axes[4].text(
            0.5,
            0.5,
            "Mask unavailable",
            ha="center",
            va="center"
        )

    axes[4].set_title(
        "Predicted Mask"
    )

    for ax in axes:

        ax.axis("off")

    if predicted_label is None:

        prediction_text = "Unavailable"

    else:

        prediction_text = (
            "Defective"
            if predicted_label == 1
            else "Normal"
        )

    score_text = (
        f"{predicted_score:.4f}"
        if predicted_score is not None
        else "Unavailable"
    )

    actual_label = (
        "Normal"
        if Path(image_path).parent.name == "good"
        else "Defective"
    )

    fig.suptitle(
        f"{model_config} | "
        f"Actual: {actual_label} | "
        f"Prediction: {prediction_text} | "
        f"Anomaly Score: {score_text}",
        fontsize=15,
        fontweight="bold"
    )

    defect_type = Path(
        image_path
    ).parent.name

    image_name = Path(
        image_path
    ).stem

    output_path = (
        output_dir
        / f"{defect_type}_{image_name}.png"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(
        f"Saved visualization: "
        f"{output_path.name}"
    )

    return output_path

def process_prediction(
    prediction,
    category,
    model_config,
    output_dir
):

    image_paths = prediction.image_path

    if isinstance(
        image_paths,
        (list, tuple)
    ):

        image_path = Path(
            image_paths[0]
        )

    else:

        image_path = Path(
            image_paths
        )

    original_image = load_original_image(
        image_path
    )

    height, width = original_image.shape[:2]

    ground_truth = load_ground_truth(
        image_path,
        category,
        height,
        width
    )

    raw_map = getattr(
        prediction,
        "anomaly_map",
        None
    )

    if raw_map is None:

        raise RuntimeError(
            "Model did not return an anomaly map."
        )

    anomaly_map = resize_map(
        raw_map,
        height,
        width
    )

    if not np.isfinite(anomaly_map).all():

        raise ValueError(
            "Non-finite anomaly map values."
        )

    print(
        f"Anomaly map range: "
        f"{anomaly_map.min():.4f} to "
        f"{anomaly_map.max():.4f}"
    )

    if (
        anomaly_map.min() < -0.0001
        or anomaly_map.max() > 1.0001
    ):

        raise RuntimeError(
            "Anomaly map is outside the expected "
            "normalized range. Verify postprocessing."
        )

    anomaly_map = np.clip(
        anomaly_map,
        0,
        1
    )

    raw_mask = getattr(
        prediction,
        "pred_mask",
        None
    )

    predicted_mask = None

    if raw_mask is not None:

        predicted_mask = resize_map(
            raw_mask,
            height,
            width,
            binary=True
        )

        predicted_mask = (
            predicted_mask > 0.5
        ).astype(np.uint8)

    predicted_score = to_scalar(
        getattr(
            prediction,
            "pred_score",
            None
        )
    )

    predicted_label = to_scalar(
        getattr(
            prediction,
            "pred_label",
            None
        )
    )

    _, overlay = create_heatmap_overlay(
        original_image,
        anomaly_map
    )

    figure_path = save_visualization(
        original_image,
        ground_truth,
        anomaly_map,
        overlay,
        predicted_mask,
        image_path,
        model_config,
        predicted_label,
        predicted_score,
        output_dir
    )

    actual_label = int(
        image_path.parent.name != "good"
    )

    return {

        "model_config": model_config,

        "category": category,

        "image_path": str(
            image_path.relative_to(DATASET_ROOT)
        ),

        "defect_type": image_path.parent.name,

        "actual_label": actual_label,

        "predicted_label": predicted_label,

        "anomaly_score": predicted_score,

        "correct_prediction": (
            actual_label == predicted_label
            if predicted_label is not None
            else None
        ),

        "figure_path": str(
            figure_path.relative_to(PROJECT_ROOT)
        )
    }

def run_configuration(
    model_name,
    category,
    k_shot=None
):

    seed_everything(SEED)

    clear_gpu_memory()

    if model_name == "WinCLIP":

        model_config = (
            f"WinCLIP_{k_shot}_shot"
        )

    else:

        model_config = "PatchCore"

    output_dir = (
        RESULTS_ROOT
        / category
        / model_config
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 65)

    print(
        f"Running {model_config} "
        f"on {category}"
    )

    print("=" * 65)

    model = None
    trainer = None
    datamodule = None
    prediction_loader = None
    predictions = None
    prediction = None

    records = []

    try:

        datamodule = create_datamodule(
            category
        )

        selected_indices = select_test_samples(
            datamodule
        )

        model = create_model(
            model_name,
            category,
            k_shot
        )

        trainer = create_trainer(
            model,
            output_dir
        )

        setup_time = prepare_model(
            model,
            trainer,
            datamodule,
            model_name
        )

        prediction_loader = create_prediction_loader(
            datamodule,
            selected_indices
        )

        print(
            "\nGenerating predictions..."
        )

        predictions = trainer.predict(
            model=model,
            dataloaders=prediction_loader,
            ckpt_path=None,
            return_predictions=True
        )

        if predictions is None:

            raise RuntimeError(
                "No predictions returned."
            )

        assert len(predictions) == len(
            selected_indices
        ), "Unexpected prediction count."

        print(
            "Prediction batches:",
            len(predictions)
        )

        for prediction in predictions:

            record = process_prediction(
                prediction,
                category,
                model_config,
                output_dir
            )

            record["setup_seconds"] = (
                setup_time
            )

            records.append(record)

        results_df = pd.DataFrame(records)

        results_df.to_csv(
            output_dir / "predictions.csv",
            index=False
        )

        print(
            f"\nCompleted {model_config}."
        )

        print(
            results_df[
                [
                    "defect_type",
                    "actual_label",
                    "predicted_label",
                    "anomaly_score",
                    "correct_prediction"
                ]
            ].to_string(index=False)
        )

    finally:

        del prediction
        del predictions
        del prediction_loader
        del trainer
        del model
        del datamodule

        clear_gpu_memory()

        print_gpu_memory(
            "After cleanup"
        )

    return records

def main():

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is not available."
        )

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    all_records = []

    for model_name, k_shot in MODEL_CONFIGS:

        records = run_configuration(
            model_name,
            CATEGORY,
            k_shot
        )

        all_records.extend(records)

    final_df = pd.DataFrame(
        all_records
    )

    output_path = (
        RESULTS_ROOT
        / CATEGORY
        / "qualitative_results.csv"
    )

    final_df.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 65)

    print(
        "QUALITATIVE EVALUATION COMPLETED"
    )

    print("=" * 65)

    print(
        "Total predictions:",
        len(final_df)
    )

    print(
        "Results saved at:",
        output_path
    )


if __name__ == "__main__":

    main()

