import json
import re
import csv
import html
from datetime import datetime
from pathlib import Path
from io import BytesIO
from collections import deque

import streamlit as st
import pandas as pd
import serial
import numpy as np
from serial.tools import list_ports
try:
    from scipy import signal as scipy_signal  # type: ignore[import-not-found]
except ImportError:
    scipy_signal = None

st.set_page_config(page_title="ALTO DRIVE | Gearbox Diagnostics", page_icon="🚘", layout="wide")

ROOT = Path(__file__).resolve().parent
BASELINE_DIR = ROOT / "Baseline_Data"
FAULT_DIR = ROOT / "Fault_Data"
RESULT_DIR = ROOT / "Analysis_Results"
SETUP_DIR = ROOT / "Recording_Setups"
RECORDING_DIR = ROOT / "Recordings"
for folder in (BASELINE_DIR, FAULT_DIR, RESULT_DIR, SETUP_DIR, RECORDING_DIR):
    folder.mkdir(exist_ok=True)

RPM_BUCKETS = {"B1": (1000, 1499), "B2": (1500, 1999), "B3": (2000, 2499), "B4": (2500, 2999), "B5": (3000, 3499)}
PAGES = ["Overview", "Baseline setup", "Baseline library", "Baseline comparison", "Live monitor", "Comparison data", "Feature analysis", "Reports"]


def saved_recording_records():
    records = []
    for meta_file in RECORDING_DIR.glob("*.json"):
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            records.append(data)
        except (OSError, json.JSONDecodeError):
            continue
    return records


def confirmed_baseline_records():
    return [record for record in saved_recording_records()
            if record.get("recording_type") == "Healthy baseline (confirmed)"
            and record.get("verified_healthy") is True]


def signal_features(values):
    if isinstance(values, pd.DataFrame):
        frame = values[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce")
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    elif isinstance(values, np.ndarray):
        frame = pd.DataFrame(values, columns=["x", "y", "z"]).apply(pd.to_numeric, errors="coerce")
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    else:
        return {}
    if len(frame) < 2:
        return {}

    # DC removal is performed before time-domain feature calculation.
    centered = frame - frame.mean(axis=0)
    features = {}
    for axis in ("x", "y", "z"):
        sample = centered[axis].to_numpy(dtype="float64")
        finite = np.isfinite(sample)
        sample = sample[finite]
        if len(sample) < 2:
            continue
        rms = float(np.sqrt(np.mean(np.square(sample))))
        peak = float(np.max(np.abs(sample)))
        peak_to_peak = float(np.ptp(sample))
        std = float(np.std(sample, ddof=0))
        # Pearson kurtosis is the fourth standardized moment (Gaussian ~3).
        kurtosis = float(np.mean(((sample - sample.mean()) / std) ** 4)) if std > 0 else 0.0
        crest = float(peak / rms) if rms > 0 else 0.0
        features.update({
            f"rms_{axis}": rms,
            f"peak_{axis}": peak,
            f"peak_to_peak_{axis}": peak_to_peak,
            f"std_{axis}": std,
            f"kurtosis_{axis}": kurtosis,
            f"crest_factor_{axis}:": crest,
        })
    # Fix an avoidable key typo while keeping feature-table iteration simple.
    if "crest_factor_x:" in features:
        for axis in ("x", "y", "z"):
            features[f"crest_factor_{axis}"] = features.pop(f"crest_factor_{axis}:")
    return features


def process_window(values, sample_rate_hz, filter_type="None", cutoff_low=None, cutoff_high=None, order=4):
    """DC removal, optional Butterworth filtering, Hann window, and FFT."""
    frame = values[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 8 or sample_rate_hz is None or sample_rate_hz <= 0:
        return None

    processed = frame.astype("float64").copy()
    processed -= processed.mean(axis=0)

    if filter_type != "None" and scipy_signal is not None:
        nyquist = sample_rate_hz / 2.0
        if filter_type == "High-pass" and cutoff_low and 0 < cutoff_low < nyquist:
            sos = scipy_signal.butter(order, cutoff_low / nyquist, btype="highpass", output="sos")
            processed = pd.DataFrame(scipy_signal.sosfiltfilt(sos, processed, axis=0),
                                     columns=["x", "y", "z"])
        elif filter_type == "Low-pass" and cutoff_high and 0 < cutoff_high < nyquist:
            sos = scipy_signal.butter(order, cutoff_high / nyquist, btype="lowpass", output="sos")
            processed = pd.DataFrame(scipy_signal.sosfiltfilt(sos, processed, axis=0),
                                     columns=["x", "y", "z"])
        elif filter_type == "Band-pass" and cutoff_low and cutoff_high and 0 < cutoff_low < cutoff_high < nyquist:
            sos = scipy_signal.butter(order, [cutoff_low / nyquist, cutoff_high / nyquist],
                                      btype="bandpass", output="sos")
            processed = pd.DataFrame(scipy_signal.sosfiltfilt(sos, processed, axis=0),
                                     columns=["x", "y", "z"])

    count = len(processed)
    window = np.hanning(count)
    window_gain = window.sum()
    if window_gain <= 0:
        return None
    spectrum = {}
    frequencies = np.fft.rfftfreq(count, d=1.0 / sample_rate_hz)
    for axis in ("x", "y", "z"):
        fft_values = np.fft.rfft(processed[axis].to_numpy(dtype="float64") * window)
        amplitudes = 2.0 * np.abs(fft_values) / window_gain
        if len(amplitudes):
            amplitudes[0] *= 0.5
        spectrum[axis] = amplitudes

    dominant = {}
    usable = np.where(frequencies >= 0.1)[0]
    for axis in ("x", "y", "z"):
        index = int(usable[np.argmax(spectrum[axis][usable])]) if len(usable) else 0
        dominant[axis] = float(frequencies[index])
    return {
        "processed": processed,
        "frequencies": frequencies,
        "amplitude": spectrum,
        "dominant_hz": dominant,
        "features": signal_features(processed),
        "frequency_resolution_hz": float(sample_rate_hz / count),
    }


GEARBOX_CONFIG_FILE = ROOT / "Gearbox_Config.json"


def load_gearbox_config():
    if not GEARBOX_CONFIG_FILE.is_file():
        return {}
    try:
        return json.loads(GEARBOX_CONFIG_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def calculate_actual_sample_rate(sensor_timestamp_ms):
    """Calculate median interval sample rate only from reliable monotonic sensor timestamps."""
    timestamps = np.asarray([float(value) for value in sensor_timestamp_ms
                             if value is not None and np.isfinite(float(value))], dtype="float64")
    if len(timestamps) < 3:
        return None
    differences = np.diff(timestamps)
    differences = differences[np.isfinite(differences) & (differences > 0)]
    if len(differences) < 2:
        return None
    median_ms = float(np.median(differences))
    if median_ms <= 0:
        return None
    return float(1000.0 / median_ms)


def calculate_recording_duration(metadata, sensor_timestamps_ms=None, host_timestamps=None):
    if sensor_timestamps_ms and len(sensor_timestamps_ms) >= 2:
        finite = [float(value) for value in sensor_timestamps_ms
                  if value is not None and np.isfinite(float(value))]
        if len(finite) >= 2 and finite[-1] > finite[0]:
            return float((finite[-1] - finite[0]) / 1000.0)
    if host_timestamps and len(host_timestamps) >= 2:
        elapsed = (host_timestamps[-1] - host_timestamps[0]).total_seconds()
        if elapsed > 0:
            return float(elapsed)
    return None


def load_monitoring_history():
    history = []
    for meta_file in sorted(RECORDING_DIR.glob("*.json")):
        try:
            metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for window in metadata.get("monitor_windows", []):
            if isinstance(window, dict):
                history.append({**window, "_recording": metadata.get("recording_name", meta_file.stem),
                                "_metadata_file": meta_file.name})
        if not metadata.get("monitor_windows"):
            for window in metadata.get("monitor_history", []):
                if isinstance(window, dict):
                    history.append({**window, "_recording": metadata.get("recording_name", meta_file.stem),
                                    "_metadata_file": meta_file.name})
    return sorted(history, key=lambda row: str(row.get("time", "")))


def evaluate_against_baseline(observed_features, baseline_features):
    results = []
    flagged = []
    deviation_scores = []
    for feature_name, observed in observed_features.items():
        finite_values = [row.get(feature_name) for row in baseline_features
                         if isinstance(row, dict) and np.isfinite(row.get(feature_name, np.nan))]
        if len(finite_values) < 3:
            continue
        series = pd.Series(finite_values, dtype="float64")
        median = float(series.median())
        mad = float((series - median).abs().median())
        spread = max(1.4826 * mad, abs(median) * 0.05, 1e-12)
        upper = median + 3.0 * spread
        lower = median - 3.0 * spread
        outside = not np.isfinite(observed) or observed < lower or observed > upper
        if outside:
            flagged.append(feature_name)
        deviation = max((lower - observed) / spread, (observed - upper) / spread, 0.0) if np.isfinite(observed) else 3.0
        deviation_scores.append(float(deviation))
        results.append({"Measurement": feature_name.replace("_", " ").upper(), "Observed": observed,
                        "Healthy median": median, "Lower limit": lower, "Upper limit": upper,
                        "Status": "Outside range" if outside else "Within range"})
    abnormal_score = 0.0
    if results:
        abnormal_score = float(np.clip(max(deviation_scores) + 0.25 * len(flagged) / len(results), 0.0, 1.0))
    return results, flagged, abnormal_score


def rpm_bucket_for(rpm):
    if rpm is None:
        return None
    return next((name for name, (low, high) in RPM_BUCKETS.items() if low <= rpm <= high), None)


def monitoring_update(previous_state, consecutive_abnormal, abnormal_ratio,
                      watch_ratio=0.25, warning_ratio=0.50, warning_windows=3,
                      high_warning_windows=6, recovery_ratio=0.15, recovery_windows=3,
                      recovery_count=0):
    """Persistence and hysteresis for statistical trend states."""
    abnormal_ratio = float(np.clip(abnormal_ratio, 0.0, 1.0))
    watch_ratio = max(0.0, min(watch_ratio, 1.0))
    warning_ratio = max(watch_ratio, min(warning_ratio, 1.0))

    if abnormal_ratio <= recovery_ratio:
        recovery_count += 1
    else:
        recovery_count = 0

    if consecutive_abnormal >= high_warning_windows and abnormal_ratio >= warning_ratio:
        state = "HIGH WARNING"
    elif consecutive_abnormal >= warning_windows and abnormal_ratio >= watch_ratio:
        state = "WARNING"
    elif abnormal_ratio >= watch_ratio or consecutive_abnormal >= 1:
        state = "WATCH"
    elif previous_state in ("WATCH", "WARNING", "HIGH WARNING") and recovery_count < recovery_windows:
        state = previous_state
    else:
        state = "NORMAL"
    return state, recovery_count


def load_recording_values(metadata):
    csv_path = RECORDING_DIR / metadata.get("csv_file", "")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing CSV: {csv_path.name}")
    frame = pd.read_csv(csv_path)
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    timestamp_column = next(
        (column for column in ("sensor_timestamp_ms", "timestamp_ms", "sensor_timestamp")
         if column in frame.columns),
        None,
    )
    if not all(axis in frame.columns for axis in ("x", "y", "z")):
        raise ValueError(f"{csv_path.name} does not have x, y, z columns")
    values = frame[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    if len(values) < 10:
        raise ValueError(f"{csv_path.name} has fewer than 10 valid samples")
    return values


@st.cache_data(show_spinner=False)
def cached_recording_features(csv_file, modified_ns):
    return signal_features(load_recording_values({"csv_file": csv_file}))


def recording_features(metadata):
    csv_file = metadata.get("csv_file", "")
    path = RECORDING_DIR / csv_file
    if not path.is_file():
        raise FileNotFoundError(f"Missing CSV: {csv_file}")
    return cached_recording_features(csv_file, path.stat().st_mtime_ns)


def close_live_connection():
    connection = st.session_state.get("live_serial")
    output = st.session_state.get("live_csv_handle")
    metadata = st.session_state.get("live_metadata")
    if connection is not None:
        try:
            connection.close()
        except (serial.SerialException, OSError):
            pass
    if output is not None:
        try:
            output.close()
        except OSError:
            pass
    if metadata:
        metadata["stopped_at"] = datetime.now().astimezone().isoformat()
        metadata["valid_sample_count"] = st.session_state.get("live_total_samples", 0)
        metadata["monitor_state"] = st.session_state.get("monitor_state", "NORMAL")
        metadata["monitor_history"] = list(st.session_state.get("monitor_history", []))
        metadata["monitor_windows"] = list(st.session_state.get("monitor_windows", []))
        sensor_timestamps = list(st.session_state.get("live_sensor_timestamps_ms", []))
        metadata["sensor_timestamps_ms"] = sensor_timestamps
        metadata["host_arrival_timestamps"] = [
            timestamp.isoformat() for timestamp in st.session_state.get("live_host_timestamps", [])
        ]
        actual_rate = calculate_actual_sample_rate(sensor_timestamps)
        metadata["actual_sample_rate_hz"] = actual_rate
        if actual_rate:
            metadata["actual_sample_rate_note"] = "Calculated from reliable, increasing sensor timestamps."
            metadata["sample_rate_hz"] = round(actual_rate)
        metadata["duration_seconds"] = calculate_recording_duration(
            metadata,
            sensor_timestamps,
            list(st.session_state.get("live_host_timestamps", [])),
        )
        try:
            recorded_values = pd.DataFrame(
                list(st.session_state.get("live_samples", [])), columns=["x", "y", "z"]
            )
            metadata["calculated_vibration_features"] = signal_features(recorded_values)
        except (KeyError, ValueError, TypeError):
            metadata["calculated_vibration_features"] = {}
        metadata["data_label_class"] = (
            "Healthy" if metadata.get("recording_type") == "Healthy baseline (confirmed)"
            and metadata.get("verified_healthy") is True
            else "Unclassified"
        )
        metadata_file = metadata.get("metadata_file")
        if metadata_file:
            try:
                (RECORDING_DIR / metadata_file).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            except OSError:
                pass
    st.session_state.live_serial = None
    st.session_state.live_csv_handle = None
    st.session_state.live_csv_writer = None
    st.session_state.live_metadata = None

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
  color-scheme: dark;
  --bg: #04070d;
  --bg-elev: rgba(11, 20, 34, 0.72);
  --bg-glass: rgba(13, 24, 42, 0.62);
  --bg-glass-strong: rgba(14, 26, 46, 0.86);
  --line: rgba(96, 172, 255, 0.14);
  --line-bright: rgba(56, 210, 255, 0.42);
  --text: #eef6ff;
  --text-soft: #b6c8dc;
  --muted: #7c93ad;
  --cyan: #22d3ee;
  --blue: #3b82f6;
  --violet: #818cf8;
  --green: #34d399;
  --amber: #fbbf24;
  --orange: #fb923c;
  --red: #fb7185;
  --grad-accent: linear-gradient(120deg, #22d3ee 0%, #3b82f6 52%, #818cf8 100%);
  --grad-surface: linear-gradient(145deg, rgba(16, 30, 52, 0.82) 0%, rgba(8, 15, 27, 0.88) 100%);
  --ease: cubic-bezier(0.22, 1, 0.36, 1);
}

/* ---------- Global Canvas & Smooth Atmospheric Grading ---------- */
html, body, [class*="css"] {
  font-family: 'Space Grotesk', system-ui, -apple-system, sans-serif;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}

.stApp {
  color: var(--text);
  background:
    radial-gradient(ellipse 68% 48% at 12% -6%, rgba(34, 211, 238, 0.14), transparent 60%),
    radial-gradient(ellipse 56% 44% at 88% 4%, rgba(129, 140, 248, 0.14), transparent 62%),
    radial-gradient(ellipse 46% 36% at 50% 105%, rgba(59, 130, 246, 0.12), transparent 65%),
    linear-gradient(180deg, #04070d 0%, #070d18 48%, #050a14 100%);
  background-attachment: fixed;
}

.stApp::before {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 0;
  background-image:
    linear-gradient(rgba(56, 189, 248, 0.025) 1px, transparent 1px),
    linear-gradient(90deg, rgba(56, 189, 248, 0.025) 1px, transparent 1px);
  background-size: 42px 42px;
  mask-image: radial-gradient(ellipse 85% 75% at 50% 30%, #000 35%, transparent 100%);
}

[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
  background: transparent;
  position: relative;
  z-index: 1;
}

[data-testid="stHeader"] {
  background: rgba(4, 7, 13, 0.72);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border-bottom: 1px solid rgba(96, 172, 255, 0.10);
}

.block-container {
  max-width: 1580px;
  padding: 1.45rem 2.15rem 4rem;
  animation: hud-enter 0.42s var(--ease) both;
}

/* ---------- Sidebar: Frosted Control Rail ---------- */
[data-testid="stSidebar"] {
  background:
    radial-gradient(circle at 18% 0%, rgba(34, 211, 238, 0.11), transparent 42%),
    linear-gradient(180deg, rgba(8, 15, 27, 0.96) 0%, rgba(5, 10, 19, 0.98) 100%);
  border-right: 1px solid rgba(96, 172, 255, 0.13);
  backdrop-filter: blur(18px);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.05rem; }
[data-testid="stSidebar"] * { font-family: 'Space Grotesk', sans-serif; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: var(--muted); }
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
  color: var(--muted);
  font-size: 0.66rem;
  font-weight: 700;
  letter-spacing: 0.18em;
  text-transform: uppercase;
}
[data-testid="stSidebar"] [role="radiogroup"] { gap: 6px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  border: 1px solid transparent;
  border-radius: 11px;
  padding: 9px 12px;
  color: #a9bfd6;
  background: transparent;
  transition: transform 0.2s var(--ease), background 0.2s var(--ease), border-color 0.2s var(--ease), color 0.2s var(--ease), box-shadow 0.2s var(--ease);
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
  background: rgba(34, 211, 238, 0.07);
  border-color: rgba(56, 210, 255, 0.22);
  color: #eef8ff;
  transform: translateX(3px);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(100deg, rgba(34, 211, 238, 0.17) 0%, rgba(59, 130, 246, 0.12) 60%, rgba(129, 140, 248, 0.07) 100%);
  border: 1px solid rgba(56, 210, 255, 0.42);
  color: #7eeeff;
  box-shadow: inset 3px 0 0 #22d3ee, 0 8px 24px rgba(34, 211, 238, 0.10);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: #9ff3ff !important; font-weight: 600; }

/* ---------- Typography ---------- */
h1, h2, h3 {
  color: var(--text);
  letter-spacing: -0.035em;
}
h1 {
  font-size: clamp(1.9rem, 3.1vw, 2.55rem);
  font-weight: 700;
  margin: 0 0 0.3rem;
  background: linear-gradient(120deg, #f4f9ff 15%, #a5ecff 65%, #c4b5fd 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}
h2 { font-size: 1.32rem; font-weight: 700; }
h3 { font-size: 1.06rem; font-weight: 600; }
p, li, label { color: var(--text-soft); }
code, pre, [data-testid="stCode"] { font-family: 'JetBrains Mono', monospace; }
a { color: #67e8f9 !important; text-decoration: none; transition: color 0.18s ease; }
a:hover { color: #a5f3fc !important; }

.eyebrow {
  color: #38e0f5;
  text-transform: uppercase;
  letter-spacing: 0.2em;
  font: 500 10px 'JetBrains Mono', monospace;
}

/* ---------- Brand Lockup ---------- */
.brand-lockup {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 4px 2px 16px;
}
.brand-mark {
  width: 40px;
  height: 40px;
  display: grid;
  place-items: center;
  border-radius: 12px;
  color: #031018;
  background: linear-gradient(135deg, #22d3ee 0%, #3b82f6 65%, #818cf8 100%);
  font-size: 20px;
  font-weight: 800;
  box-shadow: 0 0 24px rgba(34, 211, 238, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.45);
  transition: transform 0.25s var(--ease), box-shadow 0.25s var(--ease);
}
.brand-mark:hover {
  transform: scale(1.06) rotate(-2deg);
  box-shadow: 0 0 32px rgba(34, 211, 238, 0.5);
}
.brand-name {
  color: #f4f9ff;
  font-weight: 700;
  font-size: 16px;
  letter-spacing: 0.1em;
  line-height: 1.05;
}
.brand-sub {
  color: #6b88a6;
  font: 500 9.5px 'JetBrains Mono', monospace;
  letter-spacing: 0.16em;
  margin-top: 4px;
}

/* ---------- Sidebar Hardware Profile Card ---------- */
.hw-card {
  padding: 13px 14px;
  border: 1px solid rgba(96, 172, 255, 0.18);
  border-radius: 13px;
  background: linear-gradient(145deg, rgba(16, 31, 52, 0.78), rgba(7, 14, 26, 0.88));
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 8px 20px rgba(0, 0, 0, 0.25);
  margin-top: 8px;
}
.hw-item + .hw-item {
  margin-top: 11px;
  padding-top: 11px;
  border-top: 1px solid rgba(96, 172, 255, 0.10);
}
.hw-title {
  font-size: 12.5px;
  font-weight: 700;
  color: #eef6ff;
  letter-spacing: 0.03em;
}
.hw-sub {
  font: 500 9.5px 'JetBrains Mono', monospace;
  color: #7ea0be;
  letter-spacing: 0.08em;
  margin-top: 2px;
}
.link-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  margin-top: 12px;
  padding: 6px 10px;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.08);
  background: rgba(12, 22, 38, 0.75);
  font: 500 9.5px 'JetBrains Mono', monospace;
  letter-spacing: 0.09em;
}

/* ---------- Top Telemetry Bar ---------- */
.topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 11px 18px;
  margin: 0 0 22px;
  border: 1px solid var(--line);
  border-radius: 14px;
  background: linear-gradient(100deg, rgba(13, 25, 44, 0.80), rgba(10, 18, 34, 0.70));
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 10px 28px rgba(0, 0, 0, 0.24);
}
.topbar-left {
  color: #8fb0cf;
  font: 500 10px 'JetBrains Mono', monospace;
  letter-spacing: 0.14em;
}
.topbar-right {
  display: flex;
  align-items: center;
  gap: 9px;
  color: #cde3f7;
  font: 500 10px 'JetBrains Mono', monospace;
  letter-spacing: 0.1em;
}
.topbar-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  animation: beacon-pulse 2.2s ease-in-out infinite;
}

/* ---------- Page Header ---------- */
.page-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 20px;
  margin: 0 0 22px;
}
.page-kicker {
  color: #38e0f5;
  font: 500 10px 'JetBrains Mono', monospace;
  letter-spacing: 0.2em;
  text-transform: uppercase;
  margin-bottom: 6px;
}
.page-subtitle {
  color: #8fa9c4;
  font-size: 0.92rem;
  margin-top: 4px;
}
.page-index {
  color: #8fdfff;
  font: 500 10.5px 'JetBrains Mono', monospace;
  letter-spacing: 0.14em;
  border: 1px solid rgba(56, 210, 255, 0.26);
  border-radius: 999px;
  background: rgba(14, 29, 50, 0.72);
  padding: 7px 14px;
  white-space: nowrap;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06);
}

/* ---------- Hero Card + Futuristic Highway Scene ---------- */
.hero {
  position: relative;
  overflow: hidden;
  display: flex;
  align-items: stretch;
  justify-content: space-between;
  gap: 28px;
  min-height: 270px;
  padding: 30px 32px;
  margin: 0 0 22px;
  border: 1px solid rgba(56, 210, 255, 0.24);
  border-radius: 22px;
  background:
    radial-gradient(ellipse 58% 85% at 78% 48%, rgba(34, 211, 238, 0.16), transparent 62%),
    radial-gradient(ellipse 46% 70% at 15% 15%, rgba(129, 140, 248, 0.13), transparent 62%),
    linear-gradient(122deg, rgba(13, 27, 48, 0.92) 0%, rgba(7, 16, 30, 0.94) 55%, rgba(9, 19, 36, 0.92) 100%);
  box-shadow:
    0 24px 60px rgba(0, 0, 0, 0.42),
    inset 0 1px 0 rgba(255, 255, 255, 0.08);
}
.hero::after {
  content: "";
  position: absolute;
  inset: 0;
  pointer-events: none;
  background: linear-gradient(90deg, transparent 0%, rgba(34, 211, 238, 0.06) 50%, transparent 100%);
  transform: translateX(-100%);
  animation: sheen-sweep 7.5s ease-in-out infinite;
}
.hero-copy {
  position: relative;
  z-index: 2;
  align-self: center;
  flex: 1 1 42%;
  max-width: 560px;
}
.hero h2 {
  font-size: clamp(2rem, 3.5vw, 3rem);
  line-height: 1.03;
  letter-spacing: -0.045em;
  margin: 10px 0 12px;
  background: linear-gradient(115deg, #ffffff 10%, #7eeeff 58%, #a5b4fc 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}
.hero p {
  color: #a6bdd6;
  margin: 0;
  max-width: 510px;
  font-size: 0.94rem;
  line-height: 1.55;
}
.hero-status {
  display: inline-flex;
  align-items: center;
  gap: 9px;
  margin-top: 18px;
  padding: 7px 14px;
  border: 1px solid rgba(56, 210, 255, 0.30);
  border-radius: 999px;
  background: rgba(6, 16, 30, 0.72);
  color: #d6f0ff;
  font: 500 10px 'JetBrains Mono', monospace;
  letter-spacing: 0.1em;
}
.hero-status i {
  width: 8px;
  height: 8px;
  display: inline-block;
  border-radius: 50%;
  animation: beacon-pulse 2s ease-in-out infinite;
}

.hero-visual {
  position: relative;
  z-index: 2;
  width: 50%;
  min-width: 280px;
  max-width: 520px;
  display: flex;
  align-items: center;
  justify-content: center;
}
.car-static {
  width: 100%;
  max-width: 420px;
  display: flex;
  align-items: center;
  justify-content: center;
}
.car-svg {
  width: 100%;
  height: auto;
  overflow: visible;
}
.wheel-spin {
  transform-box: fill-box;
  transform-origin: center;
  animation: wheel-rotate 1.15s linear infinite;
}

/* ---------- Custom Glass Cards on Overview ---------- */
.telemetry-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}
.glass-card {
  padding: 17px 18px;
  border: 1px solid var(--line);
  border-radius: 15px;
  background: var(--grad-surface);
  backdrop-filter: blur(14px);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 10px 26px rgba(0, 0, 0, 0.24);
  transition: transform 0.22s var(--ease), border-color 0.22s var(--ease), box-shadow 0.22s var(--ease);
}
.glass-card:hover {
  transform: translateY(-2px);
  border-color: rgba(56, 210, 255, 0.36);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08), 0 14px 32px rgba(34, 211, 238, 0.10);
}
.glass-label {
  font: 500 10px 'JetBrains Mono', monospace;
  color: #7ea0be;
  letter-spacing: 0.14em;
  text-transform: uppercase;
}
.glass-value {
  font: 700 26px 'Barlow Condensed', sans-serif;
  color: #f0f8ff;
  margin-top: 6px;
  letter-spacing: 0.02em;
}
.pipeline-bar {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  padding: 14px 16px;
  border: 1px solid var(--line);
  border-radius: 15px;
  background: var(--grad-surface);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
}
.pipe-chip {
  padding: 7px 12px;
  border-radius: 999px;
  border: 1px solid rgba(56, 210, 255, 0.32);
  background: linear-gradient(135deg, rgba(34, 211, 238, 0.14), rgba(59, 130, 246, 0.12));
  color: #a8f2ff;
  font: 500 10px 'JetBrains Mono', monospace;
  letter-spacing: 0.09em;
}
.pipe-arrow {
  color: #38bdf8;
  font-size: 13px;
  font-weight: 700;
}
.state-card {
  min-height: 156px;
  padding: 20px 22px;
  border-radius: 16px;
  border: 1px solid rgba(96, 172, 255, 0.22);
  background:
    radial-gradient(circle at 86% 16%, var(--state-glow, rgba(52, 211, 153, 0.18)), transparent 52%),
    var(--grad-surface);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 14px 34px rgba(0, 0, 0, 0.28);
  transition: transform 0.22s var(--ease), border-color 0.22s var(--ease);
}
.state-card:hover {
  transform: translateY(-2px);
  border-color: rgba(56, 210, 255, 0.4);
}
.state-value {
  font: 800 34px 'Barlow Condensed', sans-serif;
  letter-spacing: 0.05em;
  margin-top: 10px;
}

/* ---------- Metric Cards ---------- */
[data-testid="stMetric"] {
  min-height: 112px;
  background: var(--grad-surface);
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 17px 19px;
  backdrop-filter: blur(14px);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 10px 26px rgba(0, 0, 0, 0.26);
  transition: transform 0.22s var(--ease), border-color 0.22s var(--ease), box-shadow 0.22s var(--ease);
}
[data-testid="stMetric"]:hover {
  transform: translateY(-3px);
  border-color: rgba(56, 210, 255, 0.38);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08), 0 16px 34px rgba(34, 211, 238, 0.12);
}
[data-testid="stMetricLabel"] {
  color: #87a3bf !important;
  font-size: 0.74rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}
[data-testid="stMetricValue"] {
  color: #f2f9ff !important;
  font-family: 'Barlow Condensed', 'JetBrains Mono', sans-serif;
  font-size: 2.15rem;
  font-weight: 700;
  letter-spacing: 0.02em;
}
[data-testid="stMetricDelta"] {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
}

/* ---------- Alerts, Expanders, DataFrames, Charts ---------- */
[data-testid="stAlert"] {
  border-radius: 13px;
  border: 1px solid rgba(56, 189, 248, 0.24);
  background: rgba(12, 24, 42, 0.78);
  backdrop-filter: blur(12px);
}
[data-testid="stExpander"] {
  border: 1px solid var(--line);
  border-radius: 14px;
  background: rgba(11, 20, 36, 0.72);
  transition: border-color 0.2s var(--ease), background 0.2s var(--ease);
}
[data-testid="stExpander"]:hover {
  border-color: rgba(56, 210, 255, 0.32);
  background: rgba(14, 26, 46, 0.80);
}
[data-testid="stExpander"] summary { color: #e8f3ff; font-weight: 600; }
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border: 1px solid var(--line);
  border-radius: 14px;
  overflow: hidden;
  background: rgba(9, 17, 30, 0.82);
  box-shadow: 0 10px 26px rgba(0, 0, 0, 0.24);
}
[data-testid="stPlotlyChart"],
[data-testid="stVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"] {
  border: 1px solid var(--line);
  border-radius: 16px;
  background: linear-gradient(160deg, rgba(11, 22, 39, 0.86), rgba(6, 13, 25, 0.90));
  padding: 10px;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04), 0 12px 30px rgba(0, 0, 0, 0.28);
}

/* ---------- Buttons: Luminous Gradient CTAs ---------- */
div.stButton > button,
div[data-testid="stFormSubmitButton"] > button,
div.stDownloadButton > button {
  min-height: 2.65rem;
  border-radius: 11px;
  border: 1px solid rgba(56, 210, 255, 0.45);
  background: linear-gradient(125deg, #0ea5e9 0%, #2563eb 55%, #6366f1 100%);
  color: #f4fbff;
  font-weight: 600;
  letter-spacing: 0.02em;
  box-shadow: 0 8px 22px rgba(37, 99, 235, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.25);
  transition: transform 0.2s var(--ease), box-shadow 0.2s var(--ease), filter 0.2s var(--ease), border-color 0.2s var(--ease);
}
div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover,
div.stDownloadButton > button:hover {
  border-color: #7eeeff;
  filter: brightness(1.08);
  color: #ffffff;
  transform: translateY(-2px);
  box-shadow: 0 12px 28px rgba(34, 211, 238, 0.32), inset 0 1px 0 rgba(255, 255, 255, 0.35);
}
div.stButton > button:active,
div[data-testid="stFormSubmitButton"] > button:active {
  transform: translateY(0px) scale(0.99);
}

/* ---------- Inputs, Selects, Uploader ---------- */
[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div,
[data-baseweb="select"] > div {
  background: rgba(8, 16, 29, 0.85);
  border: 1px solid rgba(96, 172, 255, 0.22);
  border-radius: 11px;
  color: #eef6ff;
  transition: border-color 0.18s ease, box-shadow 0.18s ease;
}
[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea { color: #eef6ff; }
[data-baseweb="input"] > div:focus-within,
[data-baseweb="textarea"] > div:focus-within,
[data-baseweb="select"] > div:focus-within {
  border-color: #22d3ee;
  box-shadow: 0 0 0 3px rgba(34, 211, 238, 0.16);
}
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="menu"] {
  background: #0d182b;
  border: 1px solid rgba(96, 172, 255, 0.24);
  border-radius: 12px;
}
[role="radiogroup"] label, [data-testid="stCheckbox"] label { color: #c7d9ec; }
[role="radiogroup"] label:has(input:checked) { color: #7eeeff; }
[data-testid="stFileUploader"] section {
  border: 1px dashed rgba(56, 210, 255, 0.38);
  border-radius: 14px;
  background: rgba(11, 22, 39, 0.65);
  transition: border-color 0.2s ease, background 0.2s ease;
}
[data-testid="stFileUploader"] section:hover {
  border-color: #22d3ee;
  background: rgba(16, 32, 56, 0.78);
}
[data-testid="stProgressBar"] > div > div {
  background: var(--grad-accent);
}
hr {
  border: none;
  height: 1px;
  background: linear-gradient(90deg, transparent, rgba(56, 189, 248, 0.28), rgba(129, 140, 248, 0.22), transparent);
  margin: 1.5rem 0;
}

/* ---------- Custom Scrollbar ---------- */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: #050a14; }
::-webkit-scrollbar-thumb {
  background: linear-gradient(180deg, rgba(34, 211, 238, 0.35), rgba(99, 102, 241, 0.35));
  border-radius: 999px;
}
::-webkit-scrollbar-thumb:hover {
  background: linear-gradient(180deg, rgba(34, 211, 238, 0.6), rgba(99, 102, 241, 0.6));
}

/* ---------- Animations ---------- */
@keyframes hud-enter {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes beacon-pulse {
  0%, 100% { transform: scale(1); opacity: 1; }
  50% { transform: scale(1.28); opacity: 0.72; }
}
@keyframes sheen-sweep {
  0%, 72% { transform: translateX(-100%); }
  100% { transform: translateX(100%); }
}
@keyframes wheel-rotate {
  from { transform: rotate(0deg); }
  to { transform: rotate(-360deg); }
}
/* ---------- Responsive ---------- */
@media (max-width: 920px) {
  .hero { flex-direction: column; padding: 24px 20px; min-height: 0; }
  .hero-visual { width: 100%; max-width: none; min-width: 0; }
  .page-index { display: none; }
}
@media (max-width: 580px) {
  .block-container { padding: 1rem 0.9rem 3rem; }
  .topbar { flex-direction: column; align-items: flex-start; }
  .car-static { max-width: 300px; }
  .telemetry-grid { grid-template-columns: 1fr; }
}
</style>
""", unsafe_allow_html=True)

# Branded navigation: format_func changes only what is displayed, not the page values
# used by the existing page-routing logic below.
nav_labels = {
    "Overview": "◈   Cockpit overview",
    "Baseline setup": "＋   Baseline setup",
    "Baseline library": "▤   Baseline library",
    "Baseline comparison": "⇄   Baseline comparison",
    "Live monitor": "◉   Live monitoring",
    "Comparison data": "▥   Comparison data",
    "Feature analysis": "⌁   Signal analysis",
    "Reports": "▧   Reports & export",
}
page_details = {
    "Overview": ("VEHICLE HEALTH / 01", "Live system status, operating conditions and recording summary."),
    "Baseline setup": ("REFERENCE DATA / 02", "Configure gearbox operating conditions and record verified reference data."),
    "Baseline library": ("DATA GARAGE / 03", "Browse saved setups, recordings and confirmed healthy baselines."),
    "Baseline comparison": ("CONDITION CHECK / 04", "Compare a recording with compatible healthy baseline data."),
    "Live monitor": ("REAL-TIME DIAGNOSTICS / 05", "Acquire sensor data and track persistent vibration changes."),
    "Comparison data": ("RECORDING ARCHIVE / 06", "Review unclassified comparison recordings without assigning fault labels."),
    "Feature analysis": ("SIGNAL LAB / 07", "Inspect accelerometer samples, time-domain features and frequency content."),
    "Reports": ("REPORT CENTRE / 08", "Review monitoring history and export structured feature datasets."),
}

st.sidebar.markdown("<div class=\"brand-lockup\"><div class=\"brand-mark\">A</div><div><div class=\"brand-name\">ALTO DRIVE</div><div class=\"brand-sub\">GEARBOX DIAGNOSTICS</div></div></div>", unsafe_allow_html=True)
st.sidebar.markdown('<div class="eyebrow">WORKSPACE</div>', unsafe_allow_html=True)
page = st.sidebar.radio("NAVIGATION", PAGES, format_func=lambda value: nav_labels.get(value, value), label_visibility="collapsed")
if st.session_state.get("live_serial") is not None and page not in ("Live monitor", "Baseline setup"):
    close_live_connection()
    st.sidebar.warning("Recording stopped because you left Live monitor.")
st.sidebar.divider()
st.sidebar.markdown('<div class="eyebrow">HARDWARE PROFILE</div>', unsafe_allow_html=True)
st.sidebar.markdown("""<div class="hw-card">
  <div class="hw-item">
    <div class="hw-title">ADXL355</div>
    <div class="hw-sub">3-AXIS LOW-NOISE ACCELEROMETER</div>
  </div>
  <div class="hw-item">
    <div class="hw-title">ESP32</div>
    <div class="hw-sub">USB SERIAL TELEMETRY BRIDGE</div>
  </div>
</div>""", unsafe_allow_html=True)
serial_state = "SERIAL STREAM ACTIVE" if st.session_state.get("live_serial") is not None else "SENSOR LINK STANDBY"
serial_colour = "#34d399" if st.session_state.get("live_serial") is not None else "#fbbf24"
st.sidebar.markdown(f'<div class="link-pill" style="color:{serial_colour};border-color:{serial_colour}44"><span class="topbar-dot" style="background:{serial_colour};box-shadow:0 0 10px {serial_colour}"></span>{serial_state}</div>', unsafe_allow_html=True)
st.sidebar.caption("Connect the sensor interface before acquisition.")
st.sidebar.divider()
st.sidebar.caption("ALTO 800 · MANUAL GEARBOX")
st.sidebar.caption("CONDITION MONITORING SYSTEM")

section, subtitle = page_details[page]
connection_text = "DATA STREAM CONNECTED" if st.session_state.get("live_serial") is not None else "WAITING FOR SENSOR DATA"
connection_dot = "#34d399" if st.session_state.get("live_serial") is not None else "#fbbf24"
st.markdown(f'<div class="topbar"><div class="topbar-left">ALTO 800 &nbsp;/&nbsp; MANUAL TRANSMISSION &nbsp;/&nbsp; VIBRATION DIAGNOSTICS</div><div class="topbar-right"><span class="topbar-dot" style="background:{connection_dot};box-shadow:0 0 12px {connection_dot}"></span>{connection_text}</div></div>', unsafe_allow_html=True)
st.markdown(f'<div class="page-head"><div><div class="page-kicker">{section}</div><h1>{page}</h1><div class="page-subtitle">{subtitle}</div></div><div class="page-index">ALTO DRIVE &nbsp;·&nbsp; v9.0</div></div>', unsafe_allow_html=True)


if page == "Overview":
    count = len(confirmed_baseline_records())
    all_records = saved_recording_records()
    total_recordings = len(all_records)
    link_status = "SERIAL STREAM ACTIVE" if st.session_state.get("live_serial") is not None else "SENSOR LINK STANDBY"
    live_metadata = st.session_state.get("live_metadata") or {}
    rpm_text = str(live_metadata.get("engine_rpm")) if live_metadata.get("engine_rpm") else "—"
    rpm_source = live_metadata.get("rpm_source", "Manual entry")
    monitoring_state = st.session_state.get("monitor_state", "NORMAL")
    gear_text = html.escape(str(live_metadata.get("gear", "Not configured")))
    load_text = html.escape(str(live_metadata.get("load", "Not configured")))
    latest_window = None
    history = list(st.session_state.get("monitor_history", []))
    if history:
        latest_window = history[-1]
        monitoring_state = latest_window.get("state", monitoring_state)
    state_colour = {"NORMAL": "#34d399", "WATCH": "#fbbf24", "WARNING": "#fb923c", "HIGH WARNING": "#fb7185"}.get(monitoring_state, "#94a3b8")
    state_glow = {"NORMAL": "rgba(52,211,153,0.22)", "WATCH": "rgba(251,191,36,0.22)", "WARNING": "rgba(251,146,60,0.24)", "HIGH WARNING": "rgba(251,113,133,0.28)"}.get(monitoring_state, "rgba(148,163,184,0.18)")
    hero_dot = "#34d399" if st.session_state.get("live_serial") is not None else "#fbbf24"
    st.markdown(f'''<section class="hero">
      <div class="hero-copy">
        <div class="eyebrow">ALTO 800 / VEHICLE DIAGNOSTIC COCKPIT</div>
        <h2>Gearbox condition.<br>At a glance.</h2>
        <p>Monitor real-time vibration telemetry, manage verified healthy baselines and track persistent anomalies across operating conditions.</p>
        <span class="hero-status"><i style="background:{hero_dot};box-shadow:0 0 12px {hero_dot}"></i>{link_status}</span>
      </div>
      <div class="hero-visual">
        <div class="car-static">
          <svg class="car-svg" viewBox="0 0 460 190" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Car structure">
            <!-- Ground line -->
            <line x1="28" y1="164" x2="432" y2="164" stroke="rgba(148,163,184,0.28)" stroke-width="2" stroke-linecap="round"/>
            <!-- Main body silhouette -->
            <path d="M52 134 L56 102 C58 92 66 86 76 84 L126 78 L166 42 C175 34 186 30 198 30 L282 30 C304 30 322 39 336 56 L362 84 L402 92 C414 95 422 104 422 116 L422 134 C422 140 417 144 411 144 L378 144 A34 34 0 0 0 310 144 L158 144 A34 34 0 0 0 90 144 L62 144 C56 144 52 140 52 134 Z"
                  fill="rgba(226,232,240,0.08)" stroke="#94a3b8" stroke-width="2.5" stroke-linejoin="round"/>
            <!-- Side windows -->
            <path d="M140 78 L173 48 C180 42 189 39 198 39 L232 39 L232 78 Z"
                  fill="rgba(15,23,42,0.72)" stroke="#64748b" stroke-width="2" stroke-linejoin="round"/>
            <path d="M242 39 L280 39 C297 39 312 46 323 59 L340 78 L242 78 Z"
                  fill="rgba(15,23,42,0.72)" stroke="#64748b" stroke-width="2" stroke-linejoin="round"/>
            <!-- Door seam & handles -->
            <line x1="237" y1="78" x2="237" y2="140" stroke="rgba(148,163,184,0.45)" stroke-width="1.5"/>
            <line x1="158" y1="90" x2="174" y2="90" stroke="#94a3b8" stroke-width="2.5" stroke-linecap="round"/>
            <line x1="252" y1="90" x2="268" y2="90" stroke="#94a3b8" stroke-width="2.5" stroke-linecap="round"/>
            <!-- Body character line -->
            <path d="M64 108 L412 108" stroke="rgba(148,163,184,0.28)" stroke-width="1.5"/>
            <!-- Side mirror -->
            <path d="M142 79 L154 79 L158 88 L142 88 Z" fill="rgba(148,163,184,0.22)" stroke="#94a3b8" stroke-width="1.5" stroke-linejoin="round"/>
            <!-- Taillight & headlight -->
            <rect x="408" y="96" width="14" height="10" rx="3" fill="rgba(251,113,133,0.45)" stroke="#fb7185" stroke-width="1.2"/>
            <rect x="54" y="96" width="16" height="10" rx="3" fill="rgba(226,232,240,0.45)" stroke="#cbd5e1" stroke-width="1.2"/>
            <!-- Front wheel (rotating counter-clockwise for leftward motion) -->
            <g class="wheel-spin">
              <circle cx="124" cy="136" r="28" fill="#0f172a" stroke="#94a3b8" stroke-width="2.5"/>
              <circle cx="124" cy="136" r="23" fill="none" stroke="rgba(148,163,184,0.32)" stroke-width="2" stroke-dasharray="6 8"/>
              <circle cx="124" cy="136" r="16" fill="#1e293b" stroke="#64748b" stroke-width="2"/>
              <line x1="124" y1="120" x2="124" y2="152" stroke="#94a3b8" stroke-width="1.8" stroke-linecap="round"/>
              <line x1="110.1" y1="128" x2="137.9" y2="144" stroke="#94a3b8" stroke-width="1.8" stroke-linecap="round"/>
              <line x1="110.1" y1="144" x2="137.9" y2="128" stroke="#94a3b8" stroke-width="1.8" stroke-linecap="round"/>
              <circle cx="124" cy="123.5" r="2" fill="#38e0f5"/>
              <circle cx="124" cy="136" r="5" fill="#94a3b8"/>
              <circle cx="124" cy="136" r="2" fill="#0f172a"/>
            </g>
            <!-- Rear wheel (rotating counter-clockwise for leftward motion) -->
            <g class="wheel-spin">
              <circle cx="344" cy="136" r="28" fill="#0f172a" stroke="#94a3b8" stroke-width="2.5"/>
              <circle cx="344" cy="136" r="23" fill="none" stroke="rgba(148,163,184,0.32)" stroke-width="2" stroke-dasharray="6 8"/>
              <circle cx="344" cy="136" r="16" fill="#1e293b" stroke="#64748b" stroke-width="2"/>
              <line x1="344" y1="120" x2="344" y2="152" stroke="#94a3b8" stroke-width="1.8" stroke-linecap="round"/>
              <line x1="330.1" y1="128" x2="357.9" y2="144" stroke="#94a3b8" stroke-width="1.8" stroke-linecap="round"/>
              <line x1="330.1" y1="144" x2="357.9" y2="128" stroke="#94a3b8" stroke-width="1.8" stroke-linecap="round"/>
              <circle cx="344" cy="123.5" r="2" fill="#38e0f5"/>
              <circle cx="344" cy="136" r="5" fill="#94a3b8"/>
              <circle cx="344" cy="136" r="2" fill="#0f172a"/>
            </g>
          </svg>
        </div>
      </div>
    </section>''', unsafe_allow_html=True)

    st.markdown('<div class="eyebrow" style="margin:4px 0 10px">SYSTEM SNAPSHOT</div>', unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.metric("Saved recordings", f"{total_recordings:,}")
    b.metric("Confirmed healthy baselines", f"{count:,}")
    c.metric("Engine RPM", rpm_text, help=f"RPM source: {rpm_source}")
    d.metric("Monitoring state", monitoring_state)

    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        st.markdown('<div class="eyebrow" style="margin:8px 0 10px">OPERATING CONDITION</div>', unsafe_allow_html=True)
        st.markdown(f'''<div class="telemetry-grid">
          <div class="glass-card"><div class="glass-label">SELECTED GEAR</div><div class="glass-value">{gear_text}</div></div>
          <div class="glass-card"><div class="glass-label">LOAD CONDITION</div><div class="glass-value">{load_text}</div></div>
        </div>''', unsafe_allow_html=True)
        st.markdown('<div class="eyebrow" style="margin:20px 0 10px">ACQUISITION PATH</div>', unsafe_allow_html=True)
        st.markdown('''<div class="pipeline-bar">
          <span class="pipe-chip">ADXL355</span><span class="pipe-arrow">→</span>
          <span class="pipe-chip">ESP32</span><span class="pipe-arrow">→</span>
          <span class="pipe-chip">USB SERIAL</span><span class="pipe-arrow">→</span>
          <span class="pipe-chip">PYTHON ANALYSIS</span>
        </div>''', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="eyebrow" style="margin:8px 0 10px">CONDITION INDICATOR</div>', unsafe_allow_html=True)
        st.markdown(f'''<div class="state-card" style="--state-glow:{state_glow}">
          <div class="glass-label">CURRENT MONITORING STATE</div>
          <div class="state-value" style="color:{state_colour};text-shadow:0 0 24px {state_glow}">{monitoring_state}</div>
          <div style="font-size:12px;color:#8fa9c4;margin-top:8px">{link_status}</div>
        </div>''', unsafe_allow_html=True)
        if latest_window:
            score = latest_window.get("abnormal_score", latest_window.get("abnormal_ratio"))
            if score is not None:
                st.metric("Latest abnormality score", f"{float(score):.1%}")
            st.caption(f"Latest analysis window: {latest_window.get('time', 'Time unavailable')}")
        else:
            st.caption("Live trend indicators appear here after monitoring windows are analysed.")

    st.divider()
    st.markdown('<div class="eyebrow" style="margin-bottom:8px">IMPORTANT SYSTEM NOTE</div>', unsafe_allow_html=True)
    st.caption("The current detector compares measured features with compatible healthy baselines and uses persistence/recovery logic. Its states indicate statistical abnormality, not a confirmed mechanical fault or a trained AI diagnosis.")
elif page == "Baseline setup":
    st.subheader("Prepare a healthy recording")
    st.caption("This form saves metadata only. It does not capture sensor readings.")
    name = st.text_input("Recording name", "Healthy_001")
    left,right = st.columns(2)
    with left:
        rpm = st.number_input("Engine RPM", 0, 10000, 2000, 50)
        gear = st.selectbox("Selected gear", ["1st Gear", "2nd Gear", "3rd Gear", "4th Gear", "5th Gear", "Reverse", "Neutral"])
        speed = st.number_input("Vehicle speed (km/h), if known", 0.0, 200.0, 0.0, 1.0)
    with right:
        load = st.selectbox("Load condition", ["LL - Light Load", "ML - Medium Load", "HL - High Load"])
        sample_rate = st.selectbox("Sampling frequency (Hz)", [1000, 2000, 4000], index=2)
        duration = st.selectbox("Duration (seconds)", [5, 10, 15, 20], index=1)
    mounting = st.text_input("Sensor mounting location", "Engine-side gearbox housing")
    bucket = next((key for key, (lo, hi) in RPM_BUCKETS.items() if lo <= rpm <= hi), None)
    if bucket:
        st.success(f"RPM band {bucket} · {RPM_BUCKETS[bucket][0]}–{RPM_BUCKETS[bucket][1]} RPM · {sample_rate * duration:,} expected samples per axis")
    else:
        st.warning("RPM is outside configured bands (1,000–3,499).")
    st.warning("Sensor link offline · recording control unavailable")
    if st.button("Save setup", type="primary", disabled=not bucket or not name.strip()):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name.strip())
        data = {"Recording Name": name.strip(), "Engine RPM": rpm, "RPM Bucket": bucket, "Gear": gear, "Load Condition": load, "Vehicle Speed (km/h)": speed, "Sampling Frequency (Hz)": sample_rate, "Duration (seconds)": duration, "Sensor Mounting Location": mounting, "Expected Samples Per Axis": sample_rate * duration, "Date": datetime.now().isoformat(), "Status": "Setup only - no sensor data recorded"}
        (SETUP_DIR / f"{safe}_{stamp}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        st.success("Setup saved. No vibration data was recorded.")
    st.divider()
    st.subheader("Record actual baseline or verification data")
    st.caption("This starts a real ESP32 serial recording. Confirmed baseline status is assigned only after an independent healthy verification.")
    baseline_ports = [port.device for port in list_ports.comports()]
    baseline_port = st.selectbox("ESP32 port", baseline_ports if baseline_ports else ["No port detected"],
                                 key="baseline_port")
    if st.session_state.get("live_serial") is not None:
        st.success("Baseline serial recording is active.")
        if st.button("Stop baseline recording", type="primary", key="stop_baseline_live"):
            close_live_connection()
            st.rerun()
    else:
        with st.form("baseline_actual_form"):
            baseline_name = st.text_input("Actual recording name", "Healthy_001")
            baseline_verified = st.checkbox("I independently verified this operating condition is healthy")
            baseline_baud = st.selectbox("Baud rate", [115200, 9600, 57600, 230400, 460800], index=0)
            baseline_axis_unit = st.selectbox("Axis unit", ["g", "m/s²", "Unknown"], index=0)
            start_baseline = st.form_submit_button("Start actual baseline recording", type="primary")
        if start_baseline:
            if baseline_port == "No port detected" or not baseline_name.strip():
                st.error("Connect the ESP32 and enter a recording name.")
            elif baseline_verified is False:
                st.warning("The recording will be saved as unclassified; confirmed-healthy requires this verification.")
            try:
                if baseline_port != "No port detected":
                    baseline_connection = serial.Serial(baseline_port, int(baseline_baud), timeout=0.1)
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", baseline_name.strip()).strip("_") or "baseline"
                    csv_name = f"{safe_name}_{stamp}.csv"
                    meta_name = f"{safe_name}_{stamp}.json"
                    baseline_csv = RECORDING_DIR / csv_name
                    baseline_meta = RECORDING_DIR / meta_name
                    handle = baseline_csv.open("w", newline="", encoding="utf-8")
                    writer = csv.writer(handle)
                    writer.writerow(["x", "y", "z"])
                    baseline_kind = "Healthy baseline (confirmed)" if baseline_verified else "Comparison recording (condition not confirmed)"
                    metadata = {
                        "recording_name": baseline_name.strip(),
                        "recording_type": baseline_kind,
                        "source": "ESP32 USB serial",
                        "protocol": "CSV line: x,y,z (optional sensor_timestamp_ms,x,y,z)",
                        "port": baseline_port,
                        "baud_rate": int(baseline_baud),
                        "csv_file": csv_name,
                        "engine_rpm": int(rpm),
                        "rpm_source": "Manual entry",
                        "verified_healthy": bool(baseline_verified),
                        "rpm_bucket": bucket,
                        "gear": gear,
                        "load": load,
                        "vehicle_speed_kmh": float(speed),
                        "axis_unit": baseline_axis_unit,
                        "sensor_mounting_location": mounting,
                        "analysis_window_seconds": 2,
                        "sample_rate_hz": int(sample_rate),
                        "started_at": datetime.now().astimezone().isoformat(),
                        "notes": "Actual baseline setup recording",
                        "verified_healthy": bool(baseline_verified),
                        "valid_sample_count": 0,
                    }
                    baseline_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                    st.session_state.live_serial = baseline_connection
                    st.session_state.live_csv_handle = handle
                    st.session_state.live_csv_writer = writer
                    st.session_state.live_metadata = {**metadata, "metadata_file": meta_name}
                    st.session_state.live_samples = deque(maxlen=20000)
                    st.session_state.live_sensor_timestamps_ms = deque(maxlen=20000)
                    st.session_state.live_host_timestamps = deque(maxlen=20000)
                    st.session_state.live_window_queue = deque()
                    st.session_state.live_total_samples = 0
                    st.session_state.live_bad_lines = 0
                    st.session_state.monitor_state = "NORMAL"
                    st.session_state.monitor_history = deque(maxlen=500)
                    st.session_state.monitor_windows = deque(maxlen=500)
                    st.session_state.monitor_consecutive_abnormal = 0
                    st.session_state.monitor_recovery_count = 0
                    st.rerun()
            except (serial.SerialException, OSError, ValueError) as exc:
                st.error(f"Could not start baseline serial recording: {exc}")
    if st.session_state.get("live_serial") is not None:
        @st.fragment(run_every="1s")
        def baseline_live_update():
            connection = st.session_state.live_serial
            batch = []
            sensor_times = []
            try:
                for _ in range(5000):
                    raw_line = connection.readline()
                    if not raw_line:
                        break
                    try:
                        parts = raw_line.decode("utf-8").strip().split(",")
                        if len(parts) == 3:
                            timestamp = None
                            row = tuple(float(value) for value in parts)
                        elif len(parts) == 4:
                            timestamp = float(parts[0])
                            row = tuple(float(value) for value in parts[1:])
                        else:
                            continue
                        if not all(np.isfinite(float(value)) for value in row):
                            st.session_state.live_bad_lines += 1
                            continue
                        if timestamp is not None and not np.isfinite(timestamp):
                            st.session_state.live_bad_lines += 1
                            continue
                        batch.append(row)
                        sensor_times.append(timestamp)
                    except (UnicodeDecodeError, ValueError):
                        st.session_state.live_bad_lines += 1
            except (serial.SerialException, OSError) as exc:
                st.error(f"Serial connection lost: {exc}")
                close_live_connection()
                st.rerun()
            if batch:
                st.session_state.live_csv_writer.writerows(batch)
                st.session_state.live_csv_handle.flush()
                st.session_state.live_samples.extend(batch)
                st.session_state.live_sensor_timestamps_ms.extend(sensor_times)
                for _ in batch:
                    st.session_state.live_host_timestamps.append(datetime.now().astimezone())
                st.session_state.live_total_samples += len(batch)
                metadata = st.session_state.live_metadata
                metadata["valid_sample_count"] = st.session_state.live_total_samples
                meta_path = RECORDING_DIR / metadata["metadata_file"]
                meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            c1, c2 = st.columns(2)
            c1.metric("Valid samples", st.session_state.live_total_samples)
            c2.metric("Rejected or invalid lines", st.session_state.live_bad_lines)
            if st.session_state.live_samples:
                frame = pd.DataFrame(list(st.session_state.live_samples)[-500:], columns=["x", "y", "z"])
                st.line_chart(frame, height=260)
        baseline_live_update()
    st.divider()
    st.subheader("Gearbox specifications")
    config = load_gearbox_config()
    with st.expander("Configure gear teeth, ratios, and shaft RPM"):
        c1, c2, c3 = st.columns(3)
        input_rpm = c1.number_input("Input shaft RPM", 0, 10000, int(config.get("input_shaft_rpm", 0) or 0), 50)
        relevant_shaft = c1.text_input("Relevant shaft name",
                                       config.get("relevant_shaft", "Input"))
        relevant_rpm = c1.number_input("Relevant shaft actual RPM",
                                       0, 10000,
                                       int(config.get("relevant_shaft_rpm", 0) or 0), 50)
        gear_teeth = c2.text_input("Gear tooth numbers (comma separated)",
                                    config.get("gear_teeth", ""))
        gear_ratios = c3.text_input("Gear ratios (comma separated)",
                                     config.get("gear_ratios", ""))
        shaft_notes = st.text_input("Additional shaft notes",
                                    config.get("shaft_notes", ""))
        if st.button("Save gearbox configuration"):
            teeth = [int(x.strip()) for x in gear_teeth.split(",") if x.strip().isdigit()]
            ratios = [float(x.strip()) for x in gear_ratios.split(",") if x.strip()]
            GEARBOX_CONFIG_FILE.write_text(json.dumps({
                "input_shaft_rpm": int(input_rpm) if input_rpm else None,
                "relevant_shaft": relevant_shaft.strip(),
                "relevant_shaft_rpm": int(relevant_rpm) if relevant_rpm else None,
                "gear_teeth": gear_teeth,
                "gear_ratios": gear_ratios,
                "shaft_notes": shaft_notes,
                "teeth_values": teeth,
                "ratio_values": ratios,
            }, indent=2), encoding="utf-8")
            st.success("Gearbox configuration saved.")
elif page == "Baseline library":
    st.subheader("RPM bands")
    cols = st.columns(5)
    for col, (key, (lo, hi)) in zip(cols, RPM_BUCKETS.items()):
        col.metric(key, f"{lo}–{hi}", "RPM")
    st.subheader("Saved recording setups")
    files = sorted(SETUP_DIR.glob("*.json"), reverse=True)
    if files:
        for file in files:
            try:
                data = json.loads(file.read_text(encoding="utf-8"))
                with st.expander(data.get("Recording Name", file.stem)):
                    st.json(data)
            except (OSError, json.JSONDecodeError) as exc:
                st.error(f"Could not read {file.name}: {exc}")
    else:
        st.info("No recording setups saved yet.")
    st.subheader("Actual baseline recordings")
    baseline_records = confirmed_baseline_records()
    if baseline_records:
        for record in baseline_records:
            st.write(f"• {record.get('recording_name', 'Unnamed')} — {record.get('csv_file', '')}")
    else:
        st.info("No confirmed healthy baseline recordings saved yet.")
    st.subheader("Imported recordings")
    imported = sorted(RECORDING_DIR.glob("*.json"), reverse=True)
    if imported:
        for meta_file in imported:
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                with st.expander(f"{data.get('recording_name', meta_file.stem)} · {data.get('recording_type', 'Unclassified')}"):
                    st.json(data)
                    csv_path = RECORDING_DIR / data.get("csv_file", "")
                    if csv_path.is_file():
                        st.download_button("Download CSV", csv_path.read_bytes(), file_name=csv_path.name, mime="text/csv", key=f"download_{meta_file.stem}")
                    else:
                        st.error("CSV file referenced by this metadata record is missing.")
            except (OSError, json.JSONDecodeError) as exc:
                st.error(f"Could not read {meta_file.name}: {exc}")
    else:
        st.info("No imported recordings saved yet.")
elif page == "Baseline comparison":
    st.subheader("Check for unusual vibration")
    st.caption("This first-pass statistical detector does not identify a fault type. It compares RMS and peak levels with matched, confirmed healthy recordings.")
    metadata_records = []
    for meta_file in sorted(RECORDING_DIR.glob("*.json"), reverse=True):
        try:
            metadata_records.append(json.loads(meta_file.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    candidates = [record for record in metadata_records if record.get("recording_type") == "Comparison recording (condition not confirmed)"]
    baselines = [record for record in metadata_records if record.get("recording_type") == "Healthy baseline (confirmed)"]
    if not candidates:
        st.info("Save a recording as ‘Comparison recording (condition not confirmed)’ first. It can be a saved CSV import or a recording from the Live monitor.")
    else:
        chosen_name = st.selectbox("Recording to check", [f"{r.get('recording_name', 'Unnamed')} · {r.get('saved_at', r.get('started_at', ''))}" for r in candidates])
        candidate = candidates[[f"{r.get('recording_name', 'Unnamed')} · {r.get('saved_at', r.get('started_at', ''))}" for r in candidates].index(chosen_name)]
        match_keys = ("rpm_bucket", "gear", "load", "sample_rate_hz", "axis_unit", "sensor_mounting_location")
        matching = [record for record in baselines if all(record.get(key) not in (None, "Unknown") and candidate.get(key) == record.get(key) for key in match_keys)]
        st.write("Matched healthy baselines:", len(matching))
        st.caption("Matching uses RPM band, gear, load, sample rate, and axis unit. Unknown metadata is not accepted. For reliable results, record multiple healthy runs under the same conditions.")
        if len(matching) < 3:
            st.warning("Not enough matching confirmed healthy recordings. At least 3 are required for this experimental comparison.")
        elif st.button("Compare recording", type="primary"):
            try:
                baseline_features = [recording_features(record) for record in matching]
                check_features = recording_features(candidate)
                results, flagged, abnormal_score = evaluate_against_baseline(check_features, baseline_features)
                if flagged:
                    st.error("Unusual vibration detected: one or more measured levels exceeded this baseline comparison limit. This is not a fault diagnosis.")
                else:
                    st.success("Within this baseline comparison range. This does not guarantee the gearbox is fault-free.")
                st.dataframe(pd.DataFrame(results).style.format({"Observed": "{:.6g}", "Healthy median": "{:.6g}", "Lower limit": "{:.6g}", "Upper limit": "{:.6g}"}), use_container_width=True)
                st.caption("Experimental threshold: median + 3 × robust spread, with a 5% relative spread floor. Validate and tune using real recordings before relying on results.")
                report = {"created_at": datetime.now().astimezone().isoformat(), "recording_name": candidate.get("recording_name"), "recording_file": candidate.get("csv_file"), "result": "unusual vibration detected" if flagged else "within baseline comparison range", "matched_healthy_runs": len(matching), "matching_conditions": {key: candidate.get(key) for key in match_keys}, "method": "Centered per-axis RMS and peak; median + 3 robust spreads with 5% relative floor", "features": results, "caveat": "Experimental statistical comparison only; not AI, fault identification, or a validated safety decision."}
                report_name = f"comparison_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json"
                try:
                    (RESULT_DIR / report_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
                    st.success(f"Comparison report saved as {report_name}.")
                except OSError as exc:
                    st.error(f"Could not save comparison report: {exc}")
            except (OSError, ValueError, pd.errors.ParserError) as exc:
                st.error(f"Could not compare these recordings: {exc}")
elif page == "Live monitor":
    st.subheader("Live vibration monitor")
    st.caption("Serial input protocol expected: one CSV line per sample, `x,y,z`, from the ESP32. Confirm firmware baud rate, sample timing, units, and sensor mounting before using this on the vehicle.")
    if "live_serial" not in st.session_state:
        st.session_state.live_serial = None
        st.session_state.live_csv_handle = None
        st.session_state.live_csv_writer = None
        st.session_state.live_metadata = None
        st.session_state.live_samples = deque(maxlen=20000)
        st.session_state.live_sensor_timestamps_ms = deque(maxlen=20000)
        st.session_state.live_host_timestamps = deque(maxlen=20000)
        st.session_state.live_window_queue = deque()
        st.session_state.live_total_valid = 0
        st.session_state.live_total_samples = 0
        st.session_state.live_bad_lines = 0
        st.session_state.monitor_state = "NORMAL"
        st.session_state.monitor_history = deque(maxlen=500)
        st.session_state.monitor_windows = deque(maxlen=500)
        st.session_state.monitor_consecutive_abnormal = 0
        st.session_state.monitor_recovery_count = 0
    active = st.session_state.live_serial is not None
    ports = list(list_ports.comports())
    port_names = [port.device for port in ports]
    if active:
        st.success(f"Connected on {st.session_state.live_metadata['port']} · recording to {st.session_state.live_metadata['csv_file']}")
        if st.button("Stop recording", type="primary", key="stop_live"):
            close_live_connection()
            st.rerun()
    else:
        if port_names:
            selected_port = st.selectbox("ESP32 serial port", port_names, format_func=lambda p: next((f"{x.device} — {x.description}" for x in ports if x.device == p), p))
        else:
            selected_port = st.text_input("ESP32 serial port", placeholder="For example COM3")
            st.info("No serial port detected right now. Connect the ESP32 and install its USB driver, then refresh the page; or enter the COM port manually.")
        with st.form("live_start_form"):
            live_name = st.text_input("Recording name", "Live_Recording")
            live_kind = st.selectbox("Recording status", ["Healthy baseline (confirmed)", "Comparison recording (condition not confirmed)"])
            verified_healthy = st.checkbox("I independently verified that this gearbox is healthy")
            l1, l2 = st.columns(2)
            with l1:
                live_baud = st.selectbox("ESP32 baud rate", [115200, 9600, 57600, 230400, 460800], index=0)
                live_sample_rate = st.selectbox("Configured sample rate (Hz)", ["Unknown", 1000, 2000, 4000], index=0)
                live_rpm = st.number_input("Engine RPM (0 = unknown)", min_value=0, max_value=10000, value=0, step=50)
                live_rpm_source = st.selectbox("RPM source", ["Manual entry", "External tachometer (future interface)", "Vehicle data source (future interface)"])
                live_gear = st.selectbox("Gear", ["Unknown", "1st Gear", "2nd Gear", "3rd Gear", "4th Gear", "5th Gear", "Reverse", "Neutral"])
            with l2:
                live_load = st.selectbox("Load", ["Unknown", "LL - Light Load", "ML - Medium Load", "HL - High Load"])
                live_unit = st.selectbox("Axis unit", ["Unknown", "g", "m/s²", "Other / see notes"])
                live_mount = st.text_input("Sensor mounting location", "Gearbox housing")
                live_window = st.selectbox("Analysis window (seconds)", [1, 2, 4], index=1)
                live_notes = st.text_input("Notes", placeholder="Sensor location, test conditions")
            start_live = st.form_submit_button("Connect and start recording", type="primary")
        if start_live:
            if not selected_port.strip() or not live_name.strip():
                st.error("Enter a port and recording name.")
            else:
                safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", live_name.strip()).strip("_") or "live_recording"
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                csv_name, meta_name = f"{safe_name}_{stamp}.csv", f"{safe_name}_{stamp}.json"
                csv_path, meta_path = RECORDING_DIR / csv_name, RECORDING_DIR / meta_name
                try:
                    if live_kind == "Healthy baseline (confirmed)" and not verified_healthy:
                        st.error("Confirmed healthy classification requires explicit verification.")
                        st.stop()
                    connection = serial.Serial(selected_port.strip(), int(live_baud), timeout=0.1)
                    handle = csv_path.open("w", newline="", encoding="utf-8")
                    writer = csv.writer(handle)
                    writer.writerow(["x", "y", "z"])
                    metadata = {"recording_name": live_name.strip(), "recording_type": live_kind, "source": "ESP32 USB serial", "protocol": "CSV line: x,y,z (optional extended: sensor_timestamp_ms,x,y,z)", "port": selected_port.strip(), "baud_rate": int(live_baud), "csv_file": csv_name, "engine_rpm": int(live_rpm) if live_rpm else None, "rpm_source": live_rpm_source, "rpm_bucket": rpm_bucket_for(int(live_rpm)) if live_rpm else None, "gear": live_gear, "load": live_load, "axis_unit": live_unit, "sensor_mounting_location": live_mount, "analysis_window_seconds": int(live_window), "started_at": datetime.now().astimezone().isoformat(), "notes": live_notes.strip(), "sample_rate_hz": int(live_sample_rate) if live_sample_rate != "Unknown" else None, "actual_sample_rate_hz": None, "actual_sample_rate_note": "Configured rate is not verified without timestamped samples.", "host_arrival_timestamp_note": "Serial rows are buffered; arrival time is host time, not sensor sampling time.", "verified_healthy": bool(live_kind == "Healthy baseline (confirmed)" and verified_healthy), "valid_sample_count": 0}
                    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                    st.session_state.live_serial = connection
                    st.session_state.live_csv_handle = handle
                    st.session_state.live_csv_writer = writer
                    st.session_state.live_metadata = {**metadata, "metadata_file": meta_name}
                    st.session_state.live_samples = deque(maxlen=20000)
                    st.session_state.live_sensor_timestamps_ms = deque(maxlen=20000)
                    st.session_state.live_host_timestamps = deque(maxlen=20000)
                    st.session_state.live_window_queue = deque()
                    st.session_state.live_total_valid = 0
                    st.session_state.live_total_samples = 0
                    st.session_state.live_bad_lines = 0
                    st.rerun()
                except (serial.SerialException, OSError, ValueError) as exc:
                    try:
                        if "connection" in locals() and connection.is_open:
                            connection.close()
                    except Exception:
                        pass
                    st.error(f"Could not start serial recording: {exc}. Check the port, cable, driver, baud rate, and whether another app is using the port.")

    if st.session_state.live_serial is not None:
        @st.fragment(run_every="1s")
        def live_update():
            connection = st.session_state.live_serial
            if connection is None:
                return
            batch = []
            batch_sensor_timestamps = []
            host_arrival = datetime.now().astimezone()
            try:
                for _ in range(10000):
                    raw_line = connection.readline()
                    if not raw_line:
                        break
                    try:
                        text = raw_line.decode("utf-8").strip()
                        parts = [part.strip() for part in text.split(",")]
                        if len(parts) == 3:
                            row = tuple(float(part) for part in parts)
                            sensor_timestamp = None
                        elif len(parts) == 4:
                            sensor_timestamp = float(parts[0])
                            row = tuple(float(part) for part in parts[1:])
                        else:
                            raise ValueError("expected x,y,z or sensor_timestamp_ms,x,y,z")
                    except (UnicodeDecodeError, ValueError):
                        st.session_state.live_bad_lines += 1
                        continue
                    if (not all(np.isfinite(float(value)) for value in row)
                            or (sensor_timestamp is not None and not np.isfinite(sensor_timestamp))):
                        st.session_state.live_bad_lines += 1
                        continue
                    batch.append(row)
                    batch_sensor_timestamps.append(sensor_timestamp)
            except (serial.SerialException, OSError) as exc:
                st.error(f"Serial connection lost: {exc}")
                close_live_connection()
                st.rerun()
            if batch:
                st.session_state.live_samples.extend(batch)
                st.session_state.live_window_queue.extend(batch)
                st.session_state.live_sensor_timestamps_ms.extend([
                    timestamp for timestamp in batch_sensor_timestamps
                ])
                actual_rate = calculate_actual_sample_rate(
                    list(st.session_state.live_sensor_timestamps_ms)
                )
                if actual_rate:
                    st.session_state.live_metadata["actual_sample_rate_hz"] = actual_rate
                    st.session_state.live_metadata["actual_sample_rate_note"] = (
                        "Calculated from monotonic sensor timestamps; host arrival timestamps were not used."
                    )
                for _ in batch:
                    st.session_state.live_host_timestamps.append(datetime.now().astimezone())
                st.session_state.live_csv_writer.writerows(batch)
                st.session_state.live_csv_handle.flush()
                st.session_state.live_total_samples += len(batch)
                meta_name = st.session_state.live_metadata["metadata_file"]
                meta_path = RECORDING_DIR / meta_name
                st.session_state.live_metadata["valid_sample_count"] = st.session_state.live_total_samples
                meta_path.write_text(json.dumps(st.session_state.live_metadata, indent=2), encoding="utf-8")
            total = st.session_state.live_total_samples
            okay, bad = st.columns(2)
            okay.metric("Valid samples saved", f"{total:,}")
            bad.metric("Ignored non-data lines", f"{st.session_state.live_bad_lines:,}")
            if st.session_state.live_samples:
                chart = pd.DataFrame(list(st.session_state.live_samples)[-500:], columns=["x", "y", "z"])
                st.line_chart(chart, height=300)
                live_metadata_now = st.session_state.live_metadata
                live_rate = live_metadata_now.get("sample_rate_hz")
                live_window_seconds = live_metadata_now.get("analysis_window_seconds", 2)
                if live_rate and len(st.session_state.live_samples) >= live_rate * live_window_seconds:
                    live_current = pd.DataFrame(
                        list(st.session_state.live_samples)[-(live_rate * live_window_seconds):],
                        columns=["x", "y", "z"],
                    )
                    live_features = signal_features(live_current)
                    ft_rows = [{"Axis": key[-1].upper(),
                                "RMS": live_features.get(f"rms_{key[-1]}"),
                                "Peak": live_features.get(f"peak_{key[-1]}"),
                                "Peak-to-peak": live_features.get(f"peak_to_peak_{key[-1]}"),
                                "Std": live_features.get(f"std_{key[-1]}"),
                                "Kurtosis": live_features.get(f"kurtosis_{key[-1]}"),
                                "Crest factor": live_features.get(f"crest_factor_{key[-1]}")}
                               for key in ("x", "y", "z")]
                    st.subheader("Current vibration features")
                    st.dataframe(pd.DataFrame(ft_rows).style.format("{:.6g}"), use_container_width=True)
                    fft_live = process_window(live_current, live_rate)
                    if fft_live:
                        st.subheader("Frequency spectrum")
                        st.caption(f"FFT frequency resolution: {fft_live['frequency_resolution_hz']:.3f} Hz")
                        fft_chart = pd.DataFrame({
                            "X": fft_live["amplitude"]["x"],
                            "Y": fft_live["amplitude"]["y"],
                            "Z": fft_live["amplitude"]["z"],
                        }, index=fft_live["frequencies"])
                        st.line_chart(fft_chart, height=300)
                        st.caption("Spectrum uses DC removal and a Hann window. A configured sample rate is only an acquisition setting, not a verified actual rate.")
                metadata = st.session_state.live_metadata
                matching_baselines = [record for record in confirmed_baseline_records()
                    if all(record.get(key) not in (None, "Unknown") and metadata.get(key) == record.get(key)
                           for key in ("rpm_bucket", "gear", "load", "sample_rate_hz", "axis_unit",
                                       "sensor_mounting_location"))]
                sample_rate = metadata.get("sample_rate_hz")
                analysis_seconds = metadata.get("analysis_window_seconds", 2)
                window_size = int(sample_rate * analysis_seconds) if sample_rate else 0
                if len(matching_baselines) < 3:
                    st.info(f"Live abnormality check unavailable: {len(matching_baselines)} matching healthy runs; need at least 3 with known matching conditions.")
                elif not sample_rate or window_size <= 0:
                    st.warning("Baseline monitoring disabled: configured sample rate is unknown. Enter the verified acquisition rate; it is not inferred from serial arrival.")
                elif len(st.session_state.live_samples) < window_size:
                    st.info(f"Baseline comparison will start after {window_size:,} live samples ({analysis_seconds} seconds) arrive.")
                else:
                    while len(st.session_state.live_window_queue) >= window_size:
                        window_rows = [st.session_state.live_window_queue.popleft() for _ in range(window_size)]
                        current = pd.DataFrame(window_rows, columns=["x", "y", "z"])
                        try:
                            baseline_features = [recording_features(record) for record in matching_baselines]
                            observed_features = signal_features(current)
                            results, flagged, abnormal_score = evaluate_against_baseline(
                                observed_features, baseline_features
                            )
                        except (OSError, ValueError, KeyError) as exc:
                            st.warning(f"Live feature check unavailable: {exc}")
                            results, flagged, abnormal_score = [], [], 0.0
                        abnormal_feature_ratio = len(flagged) / max(len(observed_features), 1) if observed_features else 0.0
                        abnormal_ratio = max(abnormal_score, abnormal_feature_ratio)
                        if abnormal_ratio >= 0.25:
                            st.session_state.monitor_consecutive_abnormal += 1
                        else:
                            st.session_state.monitor_consecutive_abnormal = 0

                        previous_state = st.session_state.monitor_state
                        state, recovery_count = monitoring_update(
                            previous_state,
                            st.session_state.monitor_consecutive_abnormal,
                            abnormal_ratio,
                            recovery_count=st.session_state.monitor_recovery_count,
                        )
                        st.session_state.monitor_state = state
                        st.session_state.monitor_recovery_count = recovery_count
                        now = datetime.now().astimezone().isoformat()
                        responsible = [
                            {
                                "feature": item["Measurement"],
                                "observed": item["Observed"],
                                "healthy_median": item["Healthy median"],
                                "lower_limit": item["Lower limit"],
                                "upper_limit": item["Upper limit"],
                            }
                            for item in results if item["Status"] == "Outside range"
                        ]
                        window_result = {
                            "time": now,
                            "window_samples": len(current),
                            "abnormal_score": abnormal_ratio,
                            "abnormal_feature_ratio": abnormal_feature_ratio,
                            "consecutive_abnormal": st.session_state.monitor_consecutive_abnormal,
                            "state": state,
                            "responsible_features": responsible,
                            "vibration_features": observed_features,
                        }
                        st.session_state.monitor_history.append(window_result)
                        st.session_state.monitor_windows.append(window_result)
                        metadata["monitor_windows"] = list(st.session_state.monitor_windows)
                        metadata["monitor_history"] = list(st.session_state.monitor_history)
                        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

                    if st.session_state.monitor_history:
                        latest = st.session_state.monitor_history[-1]
                        state = latest["state"]
                        abnormal_ratio = latest["abnormal_score"]
                        if state in ("WATCH", "WARNING", "HIGH WARNING"):
                            st.warning(f"Monitoring state: {state}. Latest abnormality score: {abnormal_ratio:.1%}. Statistical abnormality only.")
                        else:
                            st.success("Monitoring state: NORMAL within the recovery range.")
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Monitoring state", state)
                        m2.metric("Abnormality score", f"{abnormal_ratio:.1%}")
                        m3.metric("Consecutive abnormal windows", latest["consecutive_abnormal"])
                        history = pd.DataFrame(list(st.session_state.monitor_history))
                        st.line_chart(history.set_index("time")[["abnormal_score"]], height=220)
                        responsible = latest["responsible_features"]
                        if responsible:
                            st.subheader("Responsible vibration features")
                            st.dataframe(pd.DataFrame(responsible), use_container_width=True)
            else:
                st.info("Connected; waiting for numeric x,y,z lines from the ESP32…")
        live_update()
elif page == "Comparison data":
    st.subheader("Comparison recordings")
    st.caption("These recordings are not assigned a specific fault diagnosis.")
    candidates = [record for record in saved_recording_records() if record.get("recording_type") == "Comparison recording (condition not confirmed)"]
    if candidates:
        for record in candidates:
            st.write(f"• {record.get('recording_name', 'Unnamed')} — {record.get('csv_file', '')}")
    else:
        st.info("No comparison recordings have been saved yet.")
elif page == "Feature analysis":
    st.subheader("Inspect a vibration CSV")
    st.caption("Upload a CSV with numeric x, y, and z accelerometer columns. Sample number is used as the horizontal axis because this sample file does not include timestamps or sample rate.")
    uploaded = st.file_uploader("Choose vibration CSV", type=["csv"], help="Expected columns: x, y, z")
    if uploaded is not None:
        try:
            csv_bytes = uploaded.getvalue()
            frame = pd.read_csv(BytesIO(csv_bytes))
            frame.columns = [str(column).strip().lower() for column in frame.columns]
            timestamp_column = next(
                (column for column in ("sensor_timestamp_ms", "timestamp_ms", "sensor_timestamp")
                 if column in frame.columns),
                None,
            )
            required = ["x", "y", "z"]
            missing = [column for column in required if column not in frame.columns]
            if missing:
                st.error("Missing required column(s): " + ", ".join(missing) + ". Expected x, y, z.")
            elif frame.empty:
                st.error("The CSV has headers but no data rows.")
            else:
                values = frame[required].apply(pd.to_numeric, errors="coerce")
                values = values.replace([np.inf, -np.inf], np.nan)
                bad_rows = int(values.isna().any(axis=1).sum())
                values = values.dropna().reset_index(drop=True)
                if values.empty:
                    st.error("No rows contain valid numeric values for all three axes.")
                else:
                    if bad_rows:
                        st.warning(f"Skipped {bad_rows} row(s) with missing or non-numeric axis values.")
                    imported_actual_rate = None
                    imported_duration = None
                    if timestamp_column:
                        timestamps = pd.to_numeric(frame[timestamp_column], errors="coerce").replace(
                            [np.inf, -np.inf], np.nan
                        ).dropna().tolist()
                        imported_actual_rate = calculate_actual_sample_rate(timestamps)
                        if len(timestamps) >= 2:
                            imported_duration = (float(timestamps[-1]) - float(timestamps[0])) / 1000.0
                        st.info(
                            "Sensor timestamps detected. "
                            + (f"Actual estimated sampling frequency: {imported_actual_rate:.3f} Hz." if imported_actual_rate
                               else "Sensor timestamps are insufficient or not reliable.")
                        )
                    st.warning("Inspection only · uploaded data is not confirmed healthy/fault data and is not used to train a model.")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Valid samples", f"{len(values):,}")
                    c2.metric("Columns", "X / Y / Z")
                    c3.metric("Source", uploaded.name)
                    st.line_chart(values, height=360)
                    st.subheader("Quick measurements")
                    features = signal_features(values)
                    feature_rows = []
                    descriptions = {
                        "rms": "Root mean square: AC vibration energy.",
                        "peak": "Maximum absolute deviation from the mean.",
                        "peak_to_peak": "Maximum span between minimum and maximum.",
                        "std": "Statistical spread of the vibration signal.",
                        "kurtosis": "Pearson kurtosis: impulse/tailedness (Gaussian is near 3).",
                        "crest_factor": "Peak divided by RMS; larger values indicate transients.",
                    }
                    for axis in ("x", "y", "z"):
                        for name in ("rms", "peak", "peak_to_peak", "std", "kurtosis", "crest_factor"):
                            key = f"{name}_{axis}"
                            if key in features:
                                feature_rows.append({"Axis": axis.upper(), "Feature": name.replace("_", " ").title(),
                                                     "Value": features[key], "Description": descriptions[name]})
                    st.dataframe(pd.DataFrame(feature_rows).style.format({"Value": "{:.6g}"}), use_container_width=True)
                    st.caption("Features use DC removal and exclude incomplete/non-numeric samples.")
                    st.divider()
                    st.subheader("FFT and signal processing")
                    p1, p2, p3 = st.columns(3)
                    fft_rate = p1.number_input("Actual or configured sample rate (Hz)", 1, 200000, 4000, 100)
                    analysis_seconds = p2.selectbox("Analysis window (seconds)", [1, 2, 4], index=1)
                    filter_type = p3.selectbox("Optional filter", ["None", "High-pass", "Low-pass", "Band-pass"])
                    f1, f2, f3 = st.columns(3)
                    cutoff_low = f1.number_input("Low / high-pass cutoff (Hz)", 0.0, float(fft_rate / 2), 10.0, 1.0)
                    cutoff_high = f2.number_input("High / low-pass cutoff (Hz)", 0.0, float(fft_rate / 2), 500.0, 1.0)
                    filter_order = f3.selectbox("Butterworth order", [2, 3, 4, 5], index=2)
                    st.caption("The configured sample rate is not assumed to be actual. Verify firmware timing. The Hann window reduces FFT leakage; filtering suppresses the selected frequency range and must be documented.")
                    sample_count = int(fft_rate * analysis_seconds)
                    if len(values) < sample_count:
                        st.warning(f"Insufficient samples: {len(values):,} available; {sample_count:,} required for a complete {analysis_seconds}-second window.")
                    else:
                        current = values.iloc[-sample_count:]
                        fft_result = process_window(current, fft_rate, filter_type,
                                                    cutoff_low if cutoff_low > 0 else None,
                                                    cutoff_high if cutoff_high > 0 else None,
                                                    filter_order)
                        if fft_result:
                            st.caption(f"FFT frequency resolution: {fft_result['frequency_resolution_hz']:.3f} Hz")
                            for axis in ("x", "y", "z"):
                                st.markdown(f"**{axis.upper()} dominant frequency: {fft_result['dominant_hz'][axis]:.3f} Hz**")
                            chart_data = pd.DataFrame({
                                "x": fft_result["amplitude"]["x"],
                                "y": fft_result["amplitude"]["y"],
                                "z": fft_result["amplitude"]["z"],
                            }, index=fft_result["frequencies"])
                            st.line_chart(chart_data, height=330)
                            config = load_gearbox_config()
                            teeth = config.get("teeth_values", [])
                            gear_ratios = config.get("ratio_values", [])
                            relevant_rpm = config.get("relevant_shaft_rpm")
                            input_rpm = config.get("input_shaft_rpm")
                            rpm = relevant_rpm
                            if not rpm and gear_ratios and input_rpm:
                                selected_ratio = st.selectbox("Gear ratio", gear_ratios)
                                rpm = float(input_rpm) * float(selected_ratio)
                            if teeth and rpm:
                                tooth = st.selectbox("Gear tooth count", teeth)
                                rotational_hz = float(rpm) / 60.0
                                gmf = tooth * rotational_hz
                                chart_x = fft_result["frequencies"]
                                st.info(f"{config.get('relevant_shaft', 'Relevant shaft')} GMF = {tooth} teeth × {rotational_hz:.3f} Hz = **{gmf:.3f} Hz**; 2×GMF = **{2*gmf:.3f} Hz**.")
                                st.caption("Sidebands require actual shaft-frequency and modulation specifications. No sidebands are invented.")
                            else:
                                st.warning("GMF unavailable: enter actual gear tooth numbers and shaft RPM in Baseline setup.")
                    st.divider()
                    st.subheader("Save this recording with its context")
                    st.caption("Choose Healthy baseline only for a recording independently confirmed to be healthy. A setup plan or synthetic sample is not a baseline measurement.")
                    with st.form("save_recording_form"):
                        recording_name = st.text_input("Recording name", Path(uploaded.name).stem)
                        recording_type = st.selectbox("Recording status", ["Demo / synthetic sample", "Healthy baseline (confirmed)", "Comparison recording (condition not confirmed)"])
                        verified_import = st.checkbox("I independently verified a confirmed-healthy label")
                        m1, m2 = st.columns(2)
                        with m1:
                            rpm_value = st.number_input("Engine RPM (0 = unknown)", min_value=0, max_value=10000, value=0, step=50)
                            gear_value = st.selectbox("Gear", ["Unknown", "1st Gear", "2nd Gear", "3rd Gear", "4th Gear", "5th Gear", "Reverse", "Neutral"])
                            load_value = st.selectbox("Load", ["Unknown", "LL - Light Load", "ML - Medium Load", "HL - High Load"])
                        with m2:
                            rate_value = st.number_input("Sample rate in Hz (0 = unknown)", min_value=0, max_value=200000, value=0, step=100)
                            unit_value = st.selectbox("Axis unit", ["Unknown", "g", "m/s²", "Other / see notes"])
                            duration_value = st.number_input("Duration in seconds (0 = unknown)", min_value=0.0, max_value=86400.0, value=0.0, step=1.0)
                        notes_value = st.text_area("Notes", placeholder="Sensor location, test conditions, or how the label was confirmed")
                        save_recording = st.form_submit_button("Save CSV + metadata", type="primary")
                    if save_recording:
                        if not recording_name.strip():
                            st.error("Enter a recording name before saving.")
                        elif recording_type == "Healthy baseline (confirmed)" and not verified_import:
                            st.error("A confirmed healthy baseline requires explicit independent verification.")
                        else:
                            safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", recording_name.strip()).strip("_") or "recording"
                            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                            csv_name = f"{safe_name}_{stamp}.csv"
                            meta_name = f"{safe_name}_{stamp}.json"
                            metadata = {
                                "recording_name": recording_name.strip(),
                                "recording_type": recording_type,
                                "source_filename": uploaded.name,
                                "csv_file": csv_name,
                                "valid_sample_count": int(len(values)),
                                "axis_columns": ["x", "y", "z"],
                                "engine_rpm": int(rpm_value) if rpm_value else None,
                                "rpm_bucket": rpm_bucket_for(int(rpm_value)) if rpm_value else None,
                                "gear": gear_value,
                                "load": load_value,
                                "sample_rate_hz": (round(imported_actual_rate) if imported_actual_rate
                                                   else int(rate_value) if rate_value else None),
                                "axis_unit": unit_value,
                                "duration_seconds": float(duration_value) if duration_value else None,
                                "calculated_duration_seconds": imported_duration,
                                "actual_sample_rate_hz": imported_actual_rate,
                                "saved_at": datetime.now().astimezone().isoformat(),
                                "notes": notes_value.strip(),
                                "rpm_source": "Manual entry",
                                "sensor_mounting_location": "Unknown",
                                "calculated_vibration_features": features,
                                "model_status": "No trained AI model",
                                "data_label_class": ("Healthy" if recording_type == "Healthy baseline (confirmed)" and verified_import
                                                     else "Unclassified" if recording_type == "Comparison recording (condition not confirmed)"
                                                     else "Synthetic or unverified"),
                                "data_quality_note": "Imported CSV; hardware source and label must be verified before baseline comparison or model training."
                            }
                            csv_path = RECORDING_DIR / csv_name
                            meta_path = RECORDING_DIR / meta_name
                            try:
                                csv_path.write_bytes(csv_bytes)
                                meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                                st.success("CSV and metadata saved together. Find them under Baseline library → Imported recordings.")
                            except OSError as exc:
                                for partial in (csv_path, meta_path):
                                    try:
                                        partial.unlink(missing_ok=True)
                                    except OSError:
                                        pass
                                st.error(f"Could not save the recording: {exc}")
        except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as exc:
            st.error(f"Could not read this CSV: {exc}")
else:
    st.subheader("Comparison reports")
    records = saved_recording_records()
    dataset_rows = []
    for record in records:
        try:
            row_features = recording_features(record)
        except (OSError, ValueError):
            continue
        row = {
            "recording_name": record.get("recording_name"),
            "rpm_bucket": record.get("rpm_bucket"),
            "gear": record.get("gear"),
            "load": record.get("load"),
            "sample_rate_hz": record.get("sample_rate_hz"),
            "recording_type": record.get("recording_type"),
            "data_label_class": record.get("data_label_class",
                                           "Healthy" if record.get("recording_type") == "Healthy baseline (confirmed)" else "Unclassified"),
        }
        row.update(row_features)
        dataset_rows.append(row)
    if dataset_rows:
        dataset = pd.DataFrame(dataset_rows)
        csv_export = dataset.to_csv(index=False).encode("utf-8")
        st.download_button("Export structured dataset CSV", csv_export,
                           file_name="gearbox_feature_dataset.csv", mime="text/csv")
        st.caption("Synthetic, demo, and unclassified recordings remain separated by label. This export is not training evidence and no train/test data split is performed here.")
    history_rows = load_monitoring_history()
    if st.session_state.get("monitor_history"):
        for window in st.session_state.monitor_history:
            history_rows.append(window)
    unique_history = {}
    for window in history_rows:
        key = (window.get("_recording", ""), window.get("time", ""), window.get("window_samples", 0))
        unique_history[key] = window
    history = pd.DataFrame(list(unique_history.values()))
    if not history.empty:
        st.subheader("Current monitoring trend")
        score_col = "abnormal_score" if "abnormal_score" in history.columns else ("abnormal_ratio" if "abnormal_ratio" in history.columns else None)
        if score_col and "time" in history.columns:
            st.line_chart(history.set_index("time")[[score_col]], height=260)
        st.dataframe(history, use_container_width=True)
    reports = sorted(RESULT_DIR.glob("comparison_*.json"), reverse=True)
    if reports:
        for report_file in reports:
            try:
                report = json.loads(report_file.read_text(encoding="utf-8"))
                with st.expander(f"{report.get('recording_name', 'Recording')} · {report.get('result', 'Result pending')} · {report.get('created_at', '')}"):
                    st.json(report)
                    st.download_button("Download report JSON", report_file.read_bytes(), file_name=report_file.name, mime="application/json", key=f"report_{report_file.stem}")
            except (OSError, json.JSONDecodeError) as exc:
                st.error(f"Could not read report {report_file.name}: {exc}")
    else:
        st.info("No comparison reports yet. Reports are saved after running a comparison with enough matching baseline recordings.")
