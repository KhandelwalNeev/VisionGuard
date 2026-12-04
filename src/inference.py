import gc
import time
import tempfile
from pathlib import Path

import numpy as np
import torch

from PIL import Image

from lightning.pytorch import seed_everything

from anomalib.data import PredictDataset
from torch.utils.data import DataLoader

from anomaly_visualization import (
    create_datamodule,
    create_model,
    create_trainer,
    prepare_model,
    create_heatmap_overlay,
    resize_map,
    to_scalar,
    clear_gpu_memory
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INFERENCE_ROOT = (
    PROJECT_ROOT / "results" / "inference"
)

INFERENCE_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

SEED = 42


class VisionGuardInference:

    def __init__(self):

        self.model = None
        self.trainer = None
        self.datamodule = None

        self.active_config = None
        self.setup_seconds = None

    def release_model(self):

        self.model = None
        self.trainer = None
        self.datamodule = None

        self.active_config = None
        self.setup_seconds = None

        gc.collect()

        clear_gpu_memory()

    def initialize_model(
        self,
        model_name,
        category,
        k_shot=None
    ):

        if model_name == "PatchCore":

            k_shot = None

        config = (
            model_name,
            category,
            k_shot
        )

        # Reuse the currently initialized model

        if (
            self.active_config == config
            and self.model is not None
        ):

            print("Reusing initialized model.")

            return self.setup_seconds

        # Release previous model before loading another

        self.release_model()

        seed_everything(SEED)

        output_dir = (
            INFERENCE_ROOT
            / category
            / model_name
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        try:

            self.datamodule = create_datamodule(
                category
            )

            self.model = create_model(
                model_name,
                category,
                k_shot
            )

            self.trainer = create_trainer(
                self.model,
                output_dir
            )

            self.setup_seconds = prepare_model(
                self.model,
                self.trainer,
                self.datamodule,
                model_name
            )

            self.active_config = config

        except Exception:

            self.release_model()

            raise

        return self.setup_seconds

    def predict(self, image):

        if (
            self.model is None
            or self.trainer is None
        ):

            raise RuntimeError(
                "Initialize a model before prediction."
            )

        if isinstance(image, (str, Path)):

            with Image.open(image) as loaded_image:

                image = loaded_image.convert("RGB")

        elif isinstance(image, Image.Image):

            image = image.convert("RGB")

        else:

            raise TypeError(
                "Expected an image path or PIL image."
            )

        original_image = np.array(image)

        height, width = original_image.shape[:2]

        # Temporary file for Anomalib PredictDataset

        with tempfile.TemporaryDirectory(
            dir=INFERENCE_ROOT
        ) as temporary_directory:

            image_path = (
                Path(temporary_directory)
                / "input.png"
            )

            image.save(image_path)

            dataset = PredictDataset(
                path=image_path
            )

            prediction_loader = DataLoader(
                dataset,
                batch_size=1,
                shuffle=False,
                num_workers=0,
                collate_fn=(
                    self.datamodule
                    .test_dataloader()
                    .collate_fn
                )
            )

            start_time = time.perf_counter()

            predictions = self.trainer.predict(
                model=self.model,
                dataloaders=prediction_loader,
                ckpt_path=None,
                return_predictions=True
            )

            if torch.cuda.is_available():

                torch.cuda.synchronize()

            prediction_seconds = (
                time.perf_counter()
                - start_time
            )

            if not predictions:

                raise RuntimeError(
                    "No prediction returned."
                )

            prediction = predictions[0]

            raw_map = getattr(
                prediction,
                "anomaly_map",
                None
            )

            if raw_map is None:

                raise RuntimeError(
                    "Anomaly map unavailable."
                )

            anomaly_map = resize_map(
                raw_map,
                height,
                width
            )

            if not np.isfinite(anomaly_map).all():

                raise RuntimeError(
                    "Invalid anomaly map."
                )

            if (
                anomaly_map.min() < -0.0001
                or anomaly_map.max() > 1.0001
            ):

                raise RuntimeError(
                    "Unexpected anomaly map range."
                )

            anomaly_map = np.clip(
                anomaly_map,
                0,
                1
            )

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

            if (
                predicted_score is None
                or predicted_label is None
            ):

                raise RuntimeError(
                    "Prediction score or label unavailable."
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

            heatmap, overlay = create_heatmap_overlay(
                original_image,
                anomaly_map
            )

            result = {

                "original_image": original_image,

                "anomaly_map": anomaly_map,

                "heatmap": heatmap,

                "overlay": overlay,

                "predicted_mask": predicted_mask,

                "anomaly_score": float(
                    predicted_score
                ),

                "predicted_label": int(
                    predicted_label
                ),

                "prediction": (
                    "Defective"
                    if predicted_label
                    else "Normal"
                ),

                "prediction_seconds": (
                    prediction_seconds
                ),

                "setup_seconds": self.setup_seconds,

                "model_config": self.active_config

            }

            del prediction
            del predictions
            del prediction_loader
            del dataset

        return result
