# Gearbox vibration dashboard

## Install and run

From this folder in the VS Code terminal:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run gearbox_dashboard.py
```

Use **Baseline setup** to save a plan only; this does not create a measurement. Use **Feature analysis** to inspect and import an existing CSV. Use **Live monitor** only when ESP32 firmware is streaming the documented serial protocol. Saved files are written beside the dashboard in `Recordings/`, `Recording_Setups/`, and `Analysis_Results/`.

## ESP32 serial format expected by Live monitor

The current acquisition page expects the ESP32 to send one newline-terminated text CSV row per accelerometer sample:

```text
x,y,z
0.0248,-0.0212,-0.0339
0.2845,0.0700,0.0811
```

The header is optional; non-numeric lines are ignored. Select the ESP32 COM port and the baud rate configured in its firmware. The default UI selection is 115200 baud. The page writes raw numeric x/y/z values to a CSV and a JSON sidecar containing recording metadata. It updates the chart once per second and shows the latest 500 samples. Verify that the selected baud rate and ESP32 firmware can sustain the intended sensor sample rate without dropped lines; ASCII CSV can be too large for high-rate streams at low baud rates.

## Before using vehicle data

- Verify the ESP32 baud rate and exact serial format against the firmware.
- Confirm sensor axis units, actual sampling rate, sensor mounting location, and how RPM/load are measured. The current serial format carries only x/y/z, so sample timestamps and sample rate are not inferred.
- Choose “Healthy baseline (confirmed)” only after the gearbox condition is independently confirmed healthy. The software does not identify wear, misalignment, or other fault types.
- Keep the computer and Streamlit app running during acquisition. Press Stop recording to close the serial port and finish the file.
- When at least three matching confirmed healthy runs exist, Live monitor evaluates the latest window against their baseline and shows an experimental threshold alert. The Baseline comparison page can also compare a saved run. There is no trained AI model and the software does not diagnose fault type.

The ADXL355 must be connected to the ESP32 by compatible wiring/firmware. The dashboard connects to the ESP32 USB serial port; it does not directly drive the sensor.

## Experimental baseline comparison

The Baseline comparison page compares a recording marked as a comparison run against at least three confirmed healthy runs with matching RPM band, gear, load, sample rate, and axis units. It calculates centered per-axis RMS and peak values and flags values above a robust upper limit (median + 3 robust spreads, with a 5% floor). This is a first-pass heuristic, not a validated fault detector. It cannot name a fault and should not be used for safety-critical decisions. The threshold must be checked and calibrated using real, repeatable recordings before project conclusions are drawn.
