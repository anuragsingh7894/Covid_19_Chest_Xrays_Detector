"""Export all 5 trained models from covid_19.ipynb to notebook_models.joblib.

Uses the exact model architectures, preprocessing pipelines, dataset split,
and hyperparameters defined in covid_19.ipynb without introducing new models.
"""

from __future__ import annotations

import base64
import datetime as dt
import glob
import io
import json
import os
from pathlib import Path
import tempfile

import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import (
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    MaxPooling2D,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Reproducibility
tf.keras.utils.set_random_seed(42)

IMAGE_SIZE = (128, 128)
CLASS_NAMES = ["Covid", "Normal", "Viral Pneumonia"]
DATASET_ROOT = Path("data/Covid19-dataset")
DEFAULT_MODEL_NAME = "VGG16 + Augmentation"
VALID_EXTS = {".jpg", ".jpeg", ".png"}


def collect_paths() -> tuple[list[str], list[int], list[str], list[int]]:
    train_paths: list[str] = []
    train_labels: list[int] = []
    test_paths: list[str] = []
    test_labels: list[int] = []

    for label, class_name in enumerate(CLASS_NAMES):
        train_files = sorted(
            str(p)
            for p in (DATASET_ROOT / "train" / class_name).glob("*")
            if p.is_file() and p.suffix.lower() in VALID_EXTS
        )
        test_files = sorted(
            str(p)
            for p in (DATASET_ROOT / "test" / class_name).glob("*")
            if p.is_file() and p.suffix.lower() in VALID_EXTS
        )
        train_paths.extend(train_files)
        train_labels.extend([label] * len(train_files))
        test_paths.extend(test_files)
        test_labels.extend([label] * len(test_files))

    return train_paths, train_labels, test_paths, test_labels


def build_image_dataset(
    paths: list[str], labels: list[int], shuffle: bool = False
) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load_and_process(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE)
        image = image / 255.0
        one_hot = tf.one_hot(label, depth=len(CLASS_NAMES))
        return image, one_hot

    ds = ds.map(load_and_process, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), seed=42)
    return ds.batch(32).prefetch(tf.data.AUTOTUNE)


def dataset_to_arrays(ds: tf.data.Dataset) -> tuple[np.ndarray, np.ndarray]:
    images_list, labels_list = [], []
    for images, labels in ds:
        images_list.append(images.numpy())
        labels_list.append(labels.numpy())
    return np.concatenate(images_list), np.concatenate(labels_list)


def preprocess_for_vgg16(
    images: tf.Tensor, labels: tf.Tensor
) -> tuple[tf.Tensor, tf.Tensor]:
    return keras.applications.vgg16.preprocess_input(images * 255.0), labels


def vgg16_preprocess_np(images: np.ndarray) -> np.ndarray:
    return keras.applications.vgg16.preprocess_input(images * 255.0)


def collect_eda_records() -> list[dict]:
    records: list[dict] = []
    for split in ("train", "test"):
        for class_name in CLASS_NAMES:
            folder = DATASET_ROOT / split / class_name
            for path in sorted(folder.glob("*")):
                if not path.is_file() or path.suffix.lower() not in VALID_EXTS:
                    continue
                try:
                    raw = tf.io.decode_image(
                        tf.io.read_file(str(path)), channels=3, expand_animations=False
                    )
                    h, w = int(raw.shape[0]), int(raw.shape[1])
                    resized = tf.image.resize(raw, IMAGE_SIZE) / 255.0
                    gray = tf.image.rgb_to_grayscale(resized)
                    records.append(
                        {
                            "filename": path.name,
                            "split": split,
                            "class": class_name,
                            "width": w,
                            "height": h,
                            "aspect_ratio": round(float(w / h), 4),
                            "brightness": round(float(tf.reduce_mean(gray).numpy()), 4),
                            "contrast": round(float(tf.math.reduce_std(gray).numpy()), 4),
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"Skipped {path}: {exc}")
    return records


def load_tuner_trials() -> tuple[list[dict], dict]:
    trials: list[dict] = []
    for path in sorted(glob.glob("cnn_tuning/covid_xray/trial_*/trial.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        trials.append(
            {
                "trial_id": data["trial_id"],
                "val_accuracy": float(data.get("score") or 0.0),
                "status": data.get("status", "COMPLETED"),
                **data["hyperparameters"]["values"],
            }
        )
    if not trials:
        raise FileNotFoundError("No cnn_tuning/covid_xray trials found.")
    trials.sort(key=lambda t: t["trial_id"])
    best = max(trials, key=lambda t: t["val_accuracy"])
    return trials, best


def build_tunable_cnn_from_hp(hp: dict) -> keras.Model:
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
    x = inputs

    if hp.get("use_augmentation"):
        x = layers.RandomRotation(0.03)(x)
        x = layers.RandomZoom(0.08)(x)
        x = layers.RandomTranslation(0.05, 0.05)(x)

    num_blocks = int(hp["num_blocks"])
    for block in range(num_blocks):
        filters = int(hp[f"filters_{block}"])
        x = layers.Conv2D(
            filters, kernel_size=3, padding="same", activation="relu"
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(pool_size=2)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(int(hp["dense_units"]), activation="relu")(x)
    x = layers.Dropout(float(hp["dropout_rate"]))(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)

    tuned = keras.Model(inputs, outputs)
    lr = float(hp["learning_rate"])
    opt_name = str(hp["optimizer"])
    optimizer = (
        keras.optimizers.Adam(learning_rate=lr)
        if opt_name == "adam"
        else keras.optimizers.RMSprop(learning_rate=lr)
    )
    tuned.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return tuned


def encode_sample_xrays(
    test_paths: list[str],
    test_labels: list[int],
    default_model: keras.Model,
    per_class: int = 2,
) -> list[dict]:
    """Store a small set of real held-out test X-ray thumbnails for cloud demo."""
    samples: list[dict] = []
    for label_idx, class_name in enumerate(CLASS_NAMES):
        matching = [
            p for p, lbl in zip(test_paths, test_labels) if lbl == label_idx
        ][:per_class]
        for path in matching:
            img = Image.open(path).convert("RGB")
            # Resize for compact bundle while preserving visual clarity
            preview = img.copy()
            preview.thumbnail((320, 320))
            buf = io.BytesIO()
            preview.save(buf, format="JPEG", quality=82)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")

            # Real prediction from default model (VGG16 + Augmentation)
            arr = np.asarray(img.resize(IMAGE_SIZE), dtype=np.float32)
            arr = keras.applications.vgg16.preprocess_input(arr)
            probs = default_model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
            pred_idx = int(np.argmax(probs))

            samples.append(
                {
                    "filename": Path(path).name,
                    "true_class": class_name,
                    "pred_class": CLASS_NAMES[pred_idx],
                    "confidence": float(probs[pred_idx]),
                    "probabilities": {
                        CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))
                    },
                    "jpeg_b64": b64,
                }
            )
    return samples


def main() -> None:
    print("Collecting dataset paths and EDA records...")
    train_paths, train_labels, test_paths, test_labels = collect_paths()
    eda_records = collect_eda_records()
    eda_totals = {
        name: sum(1 for r in eda_records if r["class"] == name)
        for name in CLASS_NAMES
    }

    (
        train_paths_split,
        val_paths_split,
        train_labels_split,
        val_labels_split,
    ) = train_test_split(
        train_paths,
        train_labels,
        test_size=0.2,
        stratify=train_labels,
        random_state=42,
    )

    split_counts = {
        "Training": [int(c) for c in np.bincount(train_labels_split, minlength=len(CLASS_NAMES))],
        "Validation": [int(c) for c in np.bincount(val_labels_split, minlength=len(CLASS_NAMES))],
        "Test": [int(c) for c in np.bincount(test_labels, minlength=len(CLASS_NAMES))],
    }

    print(
        f"Split sizes -> train: {len(train_paths_split)}, "
        f"val: {len(val_paths_split)}, test: {len(test_paths)}"
    )

    train_dataset = build_image_dataset(train_paths_split, train_labels_split, shuffle=True)
    validation_dataset = build_image_dataset(val_paths_split, val_labels_split)
    test_dataset = build_image_dataset(test_paths, test_labels)

    X_train, y_train = dataset_to_arrays(train_dataset)
    X_val, y_val = dataset_to_arrays(validation_dataset)
    X_test, y_test = dataset_to_arrays(test_dataset)

    # ---- Model 1: Basic CNN (cell 32) ----
    print("\n[1/5] Training Basic CNN...")
    model = Sequential(
        [
            keras.Input(shape=(*IMAGE_SIZE, 3)),
            Conv2D(32, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(128, activation="relu"),
            Dense(len(CLASS_NAMES), activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=20,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=4, restore_best_weights=True
            )
        ],
        verbose=2,
    )

    # ---- Model 2: VGG16 Fine-Tuned (cell 34) ----
    print("\n[2/5] Training VGG16 (transfer learning + fine-tuning)...")
    vgg_train_dataset = train_dataset.map(
        preprocess_for_vgg16, num_parallel_calls=tf.data.AUTOTUNE
    )
    vgg_validation_dataset = validation_dataset.map(
        preprocess_for_vgg16, num_parallel_calls=tf.data.AUTOTUNE
    )
    vgg_base = keras.applications.VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMAGE_SIZE, 3),
    )
    vgg_base.trainable = False
    model2 = Sequential(
        [
            keras.Input(shape=(*IMAGE_SIZE, 3)),
            vgg_base,
            keras.layers.GlobalAveragePooling2D(),
            Dense(128, activation="relu"),
            Dropout(0.5),
            Dense(len(CLASS_NAMES), activation="softmax"),
        ]
    )
    model2.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    head_history = model2.fit(
        vgg_train_dataset,
        validation_data=vgg_validation_dataset,
        epochs=10,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True
            )
        ],
        verbose=2,
    )
    for layer in vgg_base.layers:
        layer.trainable = layer.name in {
            "block5_conv1",
            "block5_conv2",
            "block5_conv3",
        }
    model2.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    fine_tune_history = model2.fit(
        vgg_train_dataset,
        validation_data=vgg_validation_dataset,
        epochs=10,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True
            )
        ],
        verbose=2,
    )
    vgg_history = {
        key: head_history.history[key] + fine_tune_history.history[key]
        for key in ("accuracy", "val_accuracy", "loss", "val_loss")
    }

    # ---- Model 3: VGG16 + Augmentation (cell 36) ----
    print("\n[3/5] Training VGG16 + Augmentation (DEFAULT MODEL)...")
    train_datagen = ImageDataGenerator(
        preprocessing_function=vgg16_preprocess_np,
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.05,
        height_shift_range=0.05,
    )
    eval_datagen = ImageDataGenerator(preprocessing_function=vgg16_preprocess_np)
    train_generator = train_datagen.flow(
        X_train, y_train, batch_size=16, shuffle=True, seed=42
    )
    X_val_vgg = eval_datagen.standardize(X_val.copy())

    vgg_base3 = keras.applications.VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMAGE_SIZE, 3),
    )
    vgg_base3.trainable = False
    model3 = keras.Sequential(
        [
            keras.Input(shape=(*IMAGE_SIZE, 3)),
            vgg_base3,
            keras.layers.GlobalAveragePooling2D(),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(len(CLASS_NAMES), activation="softmax"),
        ]
    )
    model3.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model3_history = model3.fit(
        train_generator,
        validation_data=(X_val_vgg, y_val),
        epochs=10,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True
            )
        ],
        verbose=2,
    )

    # ---- Model 4: Weighted CNN (cell 40) ----
    print("\n[4/5] Training Weighted CNN...")
    class_weights_array = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CLASS_NAMES)),
        y=np.array(train_labels_split),
    )
    class_weights = {
        int(lbl): float(w) for lbl, w in enumerate(class_weights_array)
    }
    weighted_model = Sequential(
        [
            keras.Input(shape=(*IMAGE_SIZE, 3)),
            Conv2D(32, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(128, activation="relu"),
            Dropout(0.3),
            Dense(len(CLASS_NAMES), activation="softmax"),
        ]
    )
    weighted_model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    weighted_history = weighted_model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=20,
        class_weight=class_weights,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=4, restore_best_weights=True
            )
        ],
        verbose=2,
    )

    # ---- Model 5: Keras-Tuned CNN (cell 42 best trial from cnn_tuning/) ----
    print("\n[5/5] Training Keras-Tuned CNN using saved best hyperparameters...")
    tuner_trials, best_hp = load_tuner_trials()
    print(f"Best tuner trial: trial_{best_hp['trial_id']} (val_acc={best_hp['val_accuracy']:.4f})")
    tuned_model = build_tunable_cnn_from_hp(best_hp)
    tuned_history = tuned_model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=40,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
            ),
        ],
        verbose=2,
    )

    # ---- Export bundle (matching cell 47 schema + rich metadata) ----
    model_registry = {
        "VGG16 + Augmentation": (
            model3,
            "model3",
            "vgg16",
            model3_history,
            "Transfer Learning (VGG16 + Aug)",
            "Frozen ImageNet VGG16 backbone with ImageDataGenerator rotation/zoom/shift augmentation.",
        ),
        "VGG16": (
            model2,
            "model2",
            "vgg16",
            vgg_history,
            "Transfer Learning (VGG16)",
            "ImageNet VGG16 backbone with block5_conv1-3 fine-tuned on chest X-rays.",
        ),
        "Basic CNN": (
            model,
            "model",
            "rescale",
            history,
            "Convolutional Neural Network",
            "2-block Conv2D + MaxPooling + Flatten + Dense baseline CNN.",
        ),
        "Weighted CNN": (
            weighted_model,
            "weighted_model",
            "rescale",
            weighted_history,
            "Class-Weighted CNN",
            "Baseline CNN with Dropout(0.3) and balanced class weights for imbalance handling.",
        ),
        "Keras-Tuned CNN": (
            tuned_model,
            "tuned_model",
            "rescale",
            tuned_history,
            "RandomSearch Tuned CNN",
            "Best hyperparameter configuration discovered by Keras Tuner (trial_03).",
        ),
    }

    true_labels = np.argmax(y_test, axis=1)
    binary_labels = label_binarize(true_labels, classes=np.arange(len(CLASS_NAMES)))
    test_images_vgg16 = keras.applications.vgg16.preprocess_input(X_test * 255.0)
    roc_axis = np.linspace(0.0, 1.0, 101)
    exported_models: dict[str, dict] = {}

    with tempfile.TemporaryDirectory(prefix="covid_xray_export_") as temp_dir:
        for index, (
            model_name,
            (
                trained_model,
                source_name,
                preprocessing,
                training_history,
                model_type,
                description,
            ),
        ) in enumerate(model_registry.items()):
            test_images = test_images_vgg16 if preprocessing == "vgg16" else X_test
            probabilities = trained_model.predict(test_images, verbose=0)
            predicted_labels = np.argmax(probabilities, axis=1)

            class_report = classification_report(
                true_labels,
                predicted_labels,
                labels=np.arange(len(CLASS_NAMES)),
                target_names=CLASS_NAMES,
                output_dict=True,
                zero_division=0,
            )
            precision, recall, f1, _ = precision_recall_fscore_support(
                true_labels, predicted_labels, average="weighted", zero_division=0
            )

            true_positive_rates: dict[str, list[float]] = {}
            per_class_auc: dict[str, float] = {}
            for class_index, class_name in enumerate(CLASS_NAMES):
                fpr, tpr, _ = roc_curve(
                    binary_labels[:, class_index], probabilities[:, class_index]
                )
                true_positive_rates[class_name] = np.interp(
                    roc_axis, fpr, tpr
                ).tolist()
                per_class_auc[class_name] = float(
                    roc_auc_score(
                        binary_labels[:, class_index], probabilities[:, class_index]
                    )
                )

            hist_dict = {
                k: [float(v) for v in vals]
                for k, vals in (
                    training_history.items()
                    if isinstance(training_history, dict)
                    else training_history.history.items()
                )
            }
            train_acc_final = hist_dict["accuracy"][-1] if hist_dict.get("accuracy") else 0.0
            val_acc_final = hist_dict["val_accuracy"][-1] if hist_dict.get("val_accuracy") else 0.0
            total_params = int(trained_model.count_params())
            trainable_params = int(
                sum(np.prod(v.shape) for v in trained_model.trainable_variables)
            )

            report = {
                "class_names": list(CLASS_NAMES),
                "class_counts": {k: int(v) for k, v in eda_totals.items()},
                "test_accuracy": float(accuracy_score(true_labels, predicted_labels)),
                "train_accuracy_final": float(train_acc_final),
                "val_accuracy_final": float(val_acc_final),
                "overfitting": bool(train_acc_final - val_acc_final > 0.05),
                "weighted_precision": float(precision),
                "weighted_recall": float(recall),
                "weighted_f1": float(f1),
                "macro_roc_auc": float(
                    roc_auc_score(
                        binary_labels, probabilities, average="macro", multi_class="ovr"
                    )
                ),
                "per_class_auc": per_class_auc,
                "confusion_matrix": confusion_matrix(
                    true_labels,
                    predicted_labels,
                    labels=np.arange(len(CLASS_NAMES)),
                ).tolist(),
                "classification_report": class_report,
                "roc_plot": {
                    "false_positive_rates": roc_axis.tolist(),
                    "true_positive_rates": true_positive_rates,
                },
                "training_history": hist_dict,
                "test_image_count": int(len(true_labels)),
                "total_params": total_params,
                "trainable_params": trainable_params,
            }

            keras_path = Path(temp_dir) / f"model_{index}.keras"
            # Omit optimizer state so the bundle stays lean for Streamlit Cloud while keeping identical weights
            trained_model.save(keras_path, include_optimizer=False)
            exported_models[model_name] = {
                "source_model": source_name,
                "model_type": model_type,
                "description": description,
                "preprocessing": preprocessing,
                "input_size": list(trained_model.input_shape[1:3]),
                "model_keras_bytes": keras_path.read_bytes(),
                "report": report,
            }

    print("\nEncoding sample held-out test X-ray thumbnails...")
    sample_xrays = encode_sample_xrays(
        test_paths, test_labels, default_model=model3, per_class=2
    )

    bundle = {
        "format_version": 2,
        "framework": "Keras",
        "default_model": DEFAULT_MODEL_NAME,
        "class_names": list(CLASS_NAMES),
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "dataset_summary": {
            "total_images": int(sum(eda_totals.values())),
            "class_counts": {k: int(v) for k, v in eda_totals.items()},
            "split_counts": split_counts,
            "class_weights": {CLASS_NAMES[k]: round(v, 4) for k, v in class_weights.items()},
            "train_size": len(train_paths_split),
            "val_size": len(val_paths_split),
            "test_size": len(test_paths),
            "eda_records": eda_records,
        },
        "tuner_trials": tuner_trials,
        "best_tuner_hp": best_hp,
        "sample_xrays": sample_xrays,
        "models": exported_models,
    }

    bundle_path = Path.cwd() / "notebook_models.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    size_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"\nSaved {len(exported_models)} notebook models to {bundle_path} ({size_mb:.2f} MB)")
    for name, info in exported_models.items():
        r = info["report"]
        print(
            f"  - {name:22s} | Acc: {r['test_accuracy']:.4f} | "
            f"F1: {r['weighted_f1']:.4f} | AUC: {r['macro_roc_auc']:.4f} | "
            f"Params: {r['total_params']:,} (trainable: {r['trainable_params']:,})"
        )


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()
