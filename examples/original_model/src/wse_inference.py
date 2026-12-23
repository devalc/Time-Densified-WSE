"""Inference and time-series plotting for the original manuscript model.

The manifest records the original checkpoints, saved scaling parameters,
and numerical reproduction checks against the original inference workflow.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


def _asset(root, relative_path):
    root = Path(root).resolve()
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Asset paths must stay inside the package folder.")
    return path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(root):
    path = Path(root) / "models" / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            "Missing original manuscript model assets. Supply the verified "
            "models/manifest.json, ten base checkpoints, ensemble checkpoint, "
            "and saved scaling parameters."
        )
    manifest = json.loads(path.read_text())
    if manifest.get("model_version") != "original_manuscript":
        raise ValueError("This notebook requires the original manuscript model.")
    if manifest.get("verified_against_original_inference") is not True:
        raise ValueError("Original inference and asset provenance must be verified first.")
    features = manifest["predictor_order"]
    if len(features) != 17 or len(set(features)) != 17:
        raise ValueError("Exactly 17 unique predictor names in trained order are required.")
    labels = [model["label"] for model in manifest["base_models"]]
    if len(labels) != 10 or set(labels) != {f"D{i}" for i in range(10)}:
        raise ValueError("The original ten base models D0–D9 are required.")
    if manifest["stack_feature_order"] != features + [f"D{i}" for i in range(1, 10)] + ["D0"]:
        raise ValueError("The stacker requires the original 17 features then D1–D9, D0.")
    for record in manifest["base_models"] + [manifest["ensemble"]]:
        path = _asset(root, record["path"])
        if sha256(path) != record["sha256"]:
            raise ValueError(f"Model checksum mismatch: {record['path']}")
    return manifest


def scale_inputs(values, parameters, names):
    """Use stored training bounds; never refit or clip to the sample range."""
    if parameters["kind"] != "column_minmax":
        raise ValueError("Only verified original column-wise min–max scaling is supported.")
    lower = np.asarray(parameters["minimum"], dtype=np.float64)
    upper = np.asarray(parameters["maximum"], dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if lower.shape != (len(names),) or upper.shape != lower.shape:
        raise ValueError("Saved scaler dimensions do not match the feature order.")
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(upper <= lower):
        raise ValueError("Saved scaler bounds must be finite and have positive ranges.")
    if values.ndim != 2 or values.shape[1] != len(names):
        raise ValueError("Predictor matrix has the wrong shape.")
    if not np.isfinite(values).all():
        raise ValueError("Missing/non-finite inputs are not supported; no imputation is fitted.")
    return ((values - lower) / (upper - lower)).astype(np.float32)


def validate_inputs(frame, manifest):
    features = manifest["predictor_order"]
    station, date, baseline = (manifest[key] for key in ["station_column", "date_column", "baseline_column"])
    required = [station, date, baseline] + features
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(f"Missing input columns: {missing}")
    if len(frame) == 0:
        raise ValueError("At least one input row is required.")
    result = frame.copy()
    if result[station].isna().any() or result[station].astype(str).str.strip().eq("").any():
        raise ValueError("Every row requires a station identifier.")
    if result[date].isna().any():
        raise ValueError("Every row requires a date.")
    result[station] = result[station].astype(str)
    result[date] = pd.to_datetime(result[date], errors="raise")
    if result.duplicated([station, date]).any():
        raise ValueError("Supply one row per station and date; resolve duplicates upstream.")
    result[features + [baseline]] = result[features + [baseline]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(result[features + [baseline]].to_numpy(dtype=float)).all():
        raise ValueError("Inputs and stored station baselines must be finite.")
    saved = result[station].map(manifest["development_station_minima"])
    if saved.isna().any() or not result[baseline].eq(saved).all():
        raise ValueError("Each station minimum must match its saved development value.")
    return result


def _predict(model, x, batch_size):
    prediction = np.asarray(model.predict(x, batch_size=batch_size, verbose=0))
    if prediction.shape != (len(x), 1) or not np.isfinite(prediction).all():
        raise ValueError("Checkpoint returned invalid or non-finite predictions.")
    return prediction[:, 0]


def predict_frame(frame, manifest, base_models, ensemble, batch_size=512):
    """Generate all ten base outputs, final relative WSE, and absolute WSE."""
    data = validate_inputs(frame, manifest)
    features = manifest["predictor_order"]
    x = data[features].to_numpy(dtype=np.float64)
    scaled = scale_inputs(x, manifest["base_scaler"], features)
    for record in manifest["base_models"]:
        label = record["label"]
        data[label] = _predict(base_models[label], scaled, batch_size)
    stack_order = manifest["stack_feature_order"]
    stack = data[stack_order].to_numpy(dtype=np.float64)
    stack = scale_inputs(stack, manifest["stack_scaler"], stack_order)
    relative = _predict(ensemble, stack[..., None], batch_size)
    data["estimated_relative_wse_m"] = relative
    data["estimated_absolute_wse_m"] = relative.astype(np.float64) + data[manifest["baseline_column"]].to_numpy(dtype=float)
    return data


def load_models(root, manifest):
    # Training loss and optimizer state are unnecessary for saved-model inference.
    from tensorflow import keras
    models = {
        record["label"]: keras.models.load_model(_asset(root, record["path"]), compile=False)
        for record in manifest["base_models"]
    }
    ensemble = keras.models.load_model(_asset(root, manifest["ensemble"]["path"]), compile=False)
    for label, model in models.items():
        if tuple(model.input_shape[1:]) != (17,) or tuple(model.output_shape[1:]) != (1,):
            raise ValueError(f"Unexpected architecture for {label}.")
    if tuple(ensemble.input_shape[1:]) != (27, 1) or tuple(ensemble.output_shape[1:]) != (1,):
        raise ValueError("Unexpected original ensemble architecture.")
    return models, ensemble


def plot_station(predictions, manifest, station_id, output_path=None, observations=None):
    import matplotlib.pyplot as plt
    station, date = manifest["station_column"], manifest["date_column"]
    selected = predictions.loc[predictions[station].eq(str(station_id))].sort_values(date)
    if selected.empty:
        raise ValueError(f"No predictions for station {station_id}.")
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    daily_grid = selected.set_index(date).reindex(pd.date_range(selected[date].min(), selected[date].max(), freq="D"))
    ax.plot(daily_grid.index, daily_grid.estimated_absolute_wse_m,
            label="Original model ensemble", color="#2166AC", linewidth=1.9)
    if observations is not None:
        obs = observations.copy()
        obs[date] = pd.to_datetime(obs[date], errors="raise")
        obs = obs.loc[obs[station].astype(str).eq(str(station_id))]
        for reference, label, color, marker in [
            ("Hydroweb", "Hydroweb observations", "#D95F02", "o"),
            ("SWOT", "Surface Water and Ocean Topography observations", "#1B9E77", "^"),
        ]:
            points = obs.loc[obs.reference.eq(reference)]
            ax.scatter(points[date], points.observed_wse_m, label=label, color=color,
                       s=31, marker=marker, zorder=3, edgecolors="white", linewidths=0.35)
    fig.suptitle(f"Daily water surface elevation — station {station_id}", fontsize=15, fontweight="bold")
    ax.set_title(f"Original manuscript model | {selected[date].min():%Y-%m-%d} to {selected[date].max():%Y-%m-%d}", fontsize=11, pad=10)
    ax.set(xlabel="Date", ylabel="Water surface elevation (m)")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=9, loc="best")
    ax.set_xlim(selected[date].min(), selected[date].max())
    baseline = float(selected[manifest["baseline_column"]].iloc[0])
    fig.supxlabel(f"Development station minimum: {baseline:.2f} m", fontsize=9)
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300)
    return fig, ax
