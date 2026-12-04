import csv
import gc
import time

from pathlib import Path
from datetime import datetime

import torch
from lightning.pytorch import seed_everything

from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.models.image.winclip import WinClip


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = PROJECT_ROOT / "data" / "MVTecAD"
RESULTS_ROOT = PROJECT_ROOT / "results" / "winclip_clean"
EXPERIMENTS_ROOT = PROJECT_ROOT / "experiments"

RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
EXPERIMENTS_ROOT.mkdir(parents=True, exist_ok=True)

CSV_PATH = EXPERIMENTS_ROOT / "winclip_clean_results.csv"


# ==========================================
# EXPERIMENT CONFIGURATION
# ==========================================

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

SHOT_COUNTS = [0, 1, 2, 3, 4, 8]

SEED = 42
VAL_SPLIT_RATIO = 0.3


# ==========================================
# AUTOMATIC RESUME
# ==========================================

def get_completed_experiments():

    completed = set()

    if CSV_PATH.exists():

        with open(CSV_PATH, newline="", encoding="utf-8") as file:

            reader = csv.DictReader(file)

            for row in reader:

                completed.add(
                    (row["category"], int(row["k_shot"]))
                )

    return completed


# ==========================================
# SAVE RESULTS
# ==========================================

def save_result(result):

    write_header = (
        not CSV_PATH.exists()
        or CSV_PATH.stat().st_size == 0
    )

    with open(
        CSV_PATH,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(result.keys())
        )

        if write_header:
            writer.writeheader()

        writer.writerow(result)


# ==========================================
# RUN EXPERIMENT
# ==========================================

def run_experiment(category, k_shot):

    seed_everything(SEED, workers=True)

    print("\n" + "=" * 60)
    print("Category:", category)
    print("Reference images:", k_shot)
    print("=" * 60)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    # Initialize dataset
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

    # Verify validation and testing split
    datamodule.setup()

    val_paths = set(
        datamodule.val_data.samples["image_path"]
    )

    test_paths = set(
        datamodule.test_data.samples["image_path"]
    )

    assert not val_paths.intersection(test_paths), (
        "Validation and test sets overlap!"
    )

    for dataset in [datamodule.val_data, datamodule.test_data]:
        assert dataset.samples["label_index"].nunique() == 2, (
            "Evaluation split must contain both classes"
        )

    print("Validation images:", len(val_paths))
    print("Test images:", len(test_paths))
    print("Validation/test overlap: 0")

    # Initialize WinCLIP
    model = WinClip(
        class_name=category,
        k_shot=k_shot,
        visualizer = False
    )

    # Output directory
    output_dir = (
        RESULTS_ROOT
        / category
        / f"{k_shot}_shot"
    )

    # Evaluation engine
    engine = Engine(
        accelerator="gpu",
        devices=1,
        default_root_dir=output_dir
    )

    # Evaluate model
    results = engine.test(
        model=model,
        datamodule=datamodule
    )

    torch.cuda.synchronize()

    runtime = time.perf_counter() - start_time

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 2)
    )

    metrics = results[0]

    result = {
        "timestamp": datetime.now().isoformat(),
        "model": "WinCLIP",
        "category": category,
        "k_shot": k_shot,
        "seed": SEED,
        "val_split_ratio": VAL_SPLIT_RATIO,
        "validation_images": len(val_paths),
        "test_images": len(test_paths),
        "image_AUROC": metrics["image_AUROC"],
        "image_F1Score": metrics["image_F1Score"],
        "pixel_AUROC": metrics["pixel_AUROC"],
        "pixel_F1Score": metrics["pixel_F1Score"],
        "runtime_seconds": round(runtime, 2),
        "peak_gpu_memory_mb": round(peak_memory, 2)
    }

    save_result(result)

    print("\nExperiment completed successfully!")
    print(result)

    # Release memory
    del model, engine, datamodule

    gc.collect()
    torch.cuda.empty_cache()


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    print("GPU:", torch.cuda.get_device_name(0))

    completed = get_completed_experiments()

    total = len(CATEGORIES) * len(SHOT_COUNTS)

    print("Total experiments:", total)
    print("Previously completed:", len(completed))

    for category in CATEGORIES:

        for k_shot in SHOT_COUNTS:

            if (category, k_shot) in completed:

                print(
                    f"Skipping completed experiment: "
                    f"{category}, {k_shot}-shot"
                )

                continue

            run_experiment(category, k_shot)

    print("\nAll experiments completed!")
    print("Results saved to:", CSV_PATH)


if __name__ == "__main__":
    main()
