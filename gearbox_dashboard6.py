import json
import re
import csv
from datetime import datetime
from pathlib import Path
from io import BytesIO
from collections import deque

import streamlit as st
import pandas as pd
import serial
from serial.tools import list_ports

st.set_page_config(page_title="GEAR//SCOPE | Gearbox Intelligence", page_icon="◈", layout="wide")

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
    return [record for record in saved_recording_records() if record.get("recording_type") == "Healthy baseline (confirmed)"]


def signal_features(values):
    centered = values - values.mean(axis=0)
    rms = centered.pow(2).mean(axis=0) ** 0.5
    peak = centered.abs().max(axis=0)
    return {**{f"rms_{axis}": float(rms[axis]) for axis in ("x", "y", "z")},
            **{f"peak_{axis}": float(peak[axis]) for axis in ("x", "y", "z")}}


def evaluate_against_baseline(observed_features, baseline_features):
    results = []
    flagged = []
    for feature_name, observed in observed_features.items():
        series = pd.Series([row[feature_name] for row in baseline_features], dtype="float64")
        median = float(series.median())
        mad = float((series - median).abs().median())
        spread = max(1.4826 * mad, abs(median) * 0.05, 1e-12)
        upper = median + 3.0 * spread
        outside = observed > upper
        if outside:
            flagged.append(feature_name)
        results.append({"Measurement": feature_name.replace("_", " ").upper(), "Observed": observed, "Healthy median": median, "Comparison limit": upper, "Status": "Above range" if outside else "Within range"})
    return results, flagged


def rpm_bucket_for(rpm):
    if rpm is None:
        return None
    return next((name for name, (low, high) in RPM_BUCKETS.items() if low <= rpm <= high), None)


def load_recording_values(metadata):
    csv_path = RECORDING_DIR / metadata.get("csv_file", "")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing CSV: {csv_path.name}")
    frame = pd.read_csv(csv_path)
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    if not all(axis in frame.columns for axis in ("x", "y", "z")):
        raise ValueError(f"{csv_path.name} does not have x, y, z columns")
    values = frame[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce").dropna()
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
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#e8f1f6; --muted:#8495a6; --line:#263643; --cyan:#51e0d0; --bg:#08121a; }
.stApp { background: radial-gradient(ellipse at 85% 0%, #123039 0, transparent 36%), var(--bg); color:var(--ink); font-family:'Manrope',sans-serif; }
[data-testid="stSidebar"] { background:#0a151e; border-right:1px solid var(--line); }
[data-testid="stSidebar"] * { font-family:'Manrope',sans-serif; }
.block-container { padding-top:2rem; max-width:1440px; }
h1,h2,h3 { letter-spacing:-.04em; }
.eyebrow { color:var(--cyan); text-transform:uppercase; letter-spacing:.16em; font:500 11px 'DM Mono',monospace; }
.hero { border:1px solid #29414b; border-radius:18px; padding:30px 34px; background:linear-gradient(120deg,#10242d 0%,#0c1922 62%,#102b30 100%); margin:8px 0 24px; }
.hero h1 { font-size:36px; margin:8px 0 5px; }
.hero p { color:#9aacb8; margin:0; }
.status { display:inline-flex; gap:9px; align-items:center; border:1px solid #594b2b; background:#251f14; color:#f2c875; border-radius:999px; padding:8px 12px; font:12px 'DM Mono',monospace; }
.dot { width:7px;height:7px;border-radius:50%;background:#f2c875;box-shadow:0 0 12px #f2c875; }
[data-testid="stMetric"] { background:#0d1a23; border:1px solid var(--line); border-radius:14px; padding:18px 20px; }
[data-testid="stMetricLabel"] { color:var(--muted); }
div.stButton > button { border-radius:10px; border:1px solid #397b7a; background:#123538; color:#bffff5; font-weight:700; }
div.stButton > button:hover { border-color:var(--cyan); color:white; }
[data-testid="stRadio"] label { border-radius:8px; }
hr { border-color:var(--line); }
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown('<div class="eyebrow">GEAR//SCOPE</div><h2 style="margin-top:6px">Gearbox intelligence</h2>', unsafe_allow_html=True)
st.sidebar.caption("ALTO 800 · VIBRATION SYSTEM")
page = st.sidebar.radio("WORKSPACE", PAGES, label_visibility="visible")
if st.session_state.get("live_serial") is not None and page != "Live monitor":
    close_live_connection()
    st.sidebar.warning("Recording stopped because you left Live monitor.")
st.sidebar.divider()
st.sidebar.markdown('<span class="eyebrow">DEVICE STATUS</span>', unsafe_allow_html=True)
st.sidebar.caption("●  ADXL355  ·  hardware status in Live monitor")
st.sidebar.caption("●  ESP32  ·  USB serial supported")
st.sidebar.caption("Connect hardware before starting acquisition")

st.markdown('<div class="eyebrow">CONDITION MONITORING / ALTO 800</div>', unsafe_allow_html=True)
st.title(page)

if page == "Overview":
    count = len(confirmed_baseline_records())
    total_recordings = len(saved_recording_records())
    link_status = "SERIAL STREAM ACTIVE" if st.session_state.get("live_serial") is not None else "SENSOR LINK PENDING"
    st.markdown(f'<section class="hero"><div class="eyebrow">SYSTEM OVERVIEW</div><h1>Know the machine.<br>Before it fails.</h1><p>Vibration workspace for gearbox baselines, condition data, and future diagnostics.</p><br><span class="status"><i class="dot"></i> {link_status}</span></section>', unsafe_allow_html=True)
    a,b,c = st.columns(3)
    a.metric("Saved recordings", total_recordings)
    b.metric("RPM bands configured", len(RPM_BUCKETS))
    c.metric("Detector", "Experimental threshold")
    st.subheader("System pathway")
    st.info("ADXL355 → ESP32 → USB serial → Python acquisition → Features → Baseline comparison")
    st.caption("The baseline detector is an experimental statistical comparison, not a trained AI model or a diagnosis of a specific fault.")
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
    bucket = next((key for key, (lo, hi) in RPM_BUCKETS.items() if lo <= rpm <= hi), None)
    if bucket:
        st.success(f"RPM band {bucket} · {RPM_BUCKETS[bucket][0]}–{RPM_BUCKETS[bucket][1]} RPM · {sample_rate * duration:,} expected samples per axis")
    else:
        st.warning("RPM is outside configured bands (1,000–3,499).")
    st.warning("Sensor link offline · recording control unavailable")
    if st.button("Save setup", type="primary", disabled=not bucket or not name.strip()):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name.strip())
        data = {"Recording Name": name.strip(), "Engine RPM": rpm, "RPM Bucket": bucket, "Gear": gear, "Load Condition": load, "Vehicle Speed (km/h)": speed, "Sampling Frequency (Hz)": sample_rate, "Duration (seconds)": duration, "Expected Samples Per Axis": sample_rate * duration, "Date": datetime.now().isoformat(), "Status": "Setup only - no sensor data recorded"}
        (SETUP_DIR / f"{safe}_{stamp}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        st.success("Setup saved. No vibration data was recorded.")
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
        match_keys = ("rpm_bucket", "gear", "load", "sample_rate_hz", "axis_unit")
        matching = [record for record in baselines if all(record.get(key) not in (None, "Unknown") and candidate.get(key) == record.get(key) for key in match_keys)]
        st.write("Matched healthy baselines:", len(matching))
        st.caption("Matching uses RPM band, gear, load, sample rate, and axis unit. Unknown metadata is not accepted. For reliable results, record multiple healthy runs under the same conditions.")
        if len(matching) < 3:
            st.warning("Not enough matching confirmed healthy recordings. At least 3 are required for this experimental comparison.")
        elif st.button("Compare recording", type="primary"):
            try:
                baseline_features = [recording_features(record) for record in matching]
                check_features = recording_features(candidate)
                results, flagged = evaluate_against_baseline(check_features, baseline_features)
                if flagged:
                    st.error("Unusual vibration detected: one or more measured levels exceeded this baseline comparison limit. This is not a fault diagnosis.")
                else:
                    st.success("Within this baseline comparison range. This does not guarantee the gearbox is fault-free.")
                st.dataframe(pd.DataFrame(results).style.format({"Observed": "{:.6g}", "Healthy median": "{:.6g}", "Comparison limit": "{:.6g}"}), use_container_width=True)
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
        st.session_state.live_total_samples = 0
        st.session_state.live_bad_lines = 0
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
            l1, l2 = st.columns(2)
            with l1:
                live_baud = st.selectbox("ESP32 baud rate", [115200, 9600, 57600, 230400, 460800], index=0)
                live_sample_rate = st.selectbox("Configured sample rate (Hz)", ["Unknown", 1000, 2000, 4000], index=0)
                live_rpm = st.number_input("Engine RPM (0 = unknown)", min_value=0, max_value=10000, value=0, step=50)
                live_gear = st.selectbox("Gear", ["Unknown", "1st Gear", "2nd Gear", "3rd Gear", "4th Gear", "5th Gear", "Reverse", "Neutral"])
            with l2:
                live_load = st.selectbox("Load", ["Unknown", "LL - Light Load", "ML - Medium Load", "HL - High Load"])
                live_unit = st.selectbox("Axis unit", ["Unknown", "g", "m/s²", "Other / see notes"])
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
                    connection = serial.Serial(selected_port.strip(), int(live_baud), timeout=0.1)
                    handle = csv_path.open("w", newline="", encoding="utf-8")
                    writer = csv.writer(handle)
                    writer.writerow(["x", "y", "z"])
                    metadata = {"recording_name": live_name.strip(), "recording_type": live_kind, "source": "ESP32 USB serial", "protocol": "CSV line: x,y,z", "port": selected_port.strip(), "baud_rate": int(live_baud), "csv_file": csv_name, "engine_rpm": int(live_rpm) if live_rpm else None, "rpm_bucket": rpm_bucket_for(int(live_rpm)) if live_rpm else None, "gear": live_gear, "load": live_load, "axis_unit": live_unit, "started_at": datetime.now().astimezone().isoformat(), "notes": live_notes.strip(), "sample_rate_hz": int(live_sample_rate) if live_sample_rate != "Unknown" else None, "valid_sample_count": 0}
                    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                    st.session_state.live_serial = connection
                    st.session_state.live_csv_handle = handle
                    st.session_state.live_csv_writer = writer
                    st.session_state.live_metadata = {**metadata, "metadata_file": meta_name}
                    st.session_state.live_samples = deque(maxlen=20000)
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
            try:
                for _ in range(10000):
                    raw_line = connection.readline()
                    if not raw_line:
                        break
                    try:
                        text = raw_line.decode("utf-8").strip()
                        parts = [part.strip() for part in text.split(",")]
                        if len(parts) != 3:
                            raise ValueError("expected three comma-separated values")
                        row = tuple(float(part) for part in parts)
                    except (UnicodeDecodeError, ValueError):
                        st.session_state.live_bad_lines += 1
                        continue
                    batch.append(row)
            except (serial.SerialException, OSError) as exc:
                st.error(f"Serial connection lost: {exc}")
                close_live_connection()
                st.rerun()
            if batch:
                st.session_state.live_samples.extend(batch)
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
                metadata = st.session_state.live_metadata
                matching_baselines = [record for record in confirmed_baseline_records()
                    if all(record.get(key) not in (None, "Unknown") and metadata.get(key) == record.get(key)
                           for key in ("rpm_bucket", "gear", "load", "sample_rate_hz", "axis_unit"))]
                sample_rate = metadata.get("sample_rate_hz")
                window_size = int(sample_rate) if sample_rate else 500
                if len(matching_baselines) < 3:
                    st.info(f"Live abnormality check unavailable: {len(matching_baselines)} matching healthy runs; need at least 3 with known matching conditions.")
                elif len(st.session_state.live_samples) < window_size:
                    st.info(f"Baseline comparison will start after {window_size:,} live samples arrive.")
                else:
                    current = pd.DataFrame(list(st.session_state.live_samples)[-window_size:], columns=["x", "y", "z"])
                    baseline_features = [recording_features(record) for record in matching_baselines]
                    results, flagged = evaluate_against_baseline(signal_features(current), baseline_features)
                    if flagged:
                        st.error("Unusual vibration detected in the latest analysis window. This is a threshold alert, not a fault diagnosis.")
                    else:
                        st.success("Latest analysis window is within the baseline comparison range. This does not guarantee the gearbox is fault-free.")
                    st.dataframe(pd.DataFrame(results).style.format({"Observed": "{:.6g}", "Healthy median": "{:.6g}", "Comparison limit": "{:.6g}"}), use_container_width=True)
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
            required = ["x", "y", "z"]
            missing = [column for column in required if column not in frame.columns]
            if missing:
                st.error("Missing required column(s): " + ", ".join(missing) + ". Expected x, y, z.")
            elif frame.empty:
                st.error("The CSV has headers but no data rows.")
            else:
                values = frame[required].apply(pd.to_numeric, errors="coerce")
                bad_rows = int(values.isna().any(axis=1).sum())
                values = values.dropna().reset_index(drop=True)
                if values.empty:
                    st.error("No rows contain valid numeric values for all three axes.")
                else:
                    if bad_rows:
                        st.warning(f"Skipped {bad_rows} row(s) with missing or non-numeric axis values.")
                    st.warning("Inspection only · uploaded data is not confirmed healthy/fault data and is not used to train a model.")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Valid samples", f"{len(values):,}")
                    c2.metric("Columns", "X / Y / Z")
                    c3.metric("Source", uploaded.name)
                    st.line_chart(values, height=360)
                    st.subheader("Quick measurements")
                    stats = pd.DataFrame({"RMS": (values.pow(2).mean() ** 0.5), "Peak absolute": values.abs().max(), "Mean": values.mean()}).T
                    st.dataframe(stats.style.format("{:.5f}"), use_container_width=True)
                    st.caption("RMS and peak are shown in the CSV's original units. No time or frequency analysis is shown until sample rate and units are provided.")
                    st.divider()
                    st.subheader("Save this recording with its context")
                    st.caption("Choose Healthy baseline only for a recording independently confirmed to be healthy. A setup plan or synthetic sample is not a baseline measurement.")
                    with st.form("save_recording_form"):
                        recording_name = st.text_input("Recording name", Path(uploaded.name).stem)
                        recording_type = st.selectbox("Recording status", ["Demo / synthetic sample", "Healthy baseline (confirmed)", "Comparison recording (condition not confirmed)"])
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
                                "sample_rate_hz": int(rate_value) if rate_value else None,
                                "axis_unit": unit_value,
                                "duration_seconds": float(duration_value) if duration_value else None,
                                "saved_at": datetime.now().astimezone().isoformat(),
                                "notes": notes_value.strip(),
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
