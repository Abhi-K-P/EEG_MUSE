# Muse-02 Real-Time Mental State Monitor

A real-time EEG signal processing and mental-state tracking application built for the 4-channel Muse-02 headband (`TP9`, `AF7`, `AF8`, `TP10` at 256 Hz). The system runs entirely on CPU without GPU acceleration, calibrates to each user's 25-second eyes-open resting baseline, and tracks shifts across five states (`MEDITATING`, `CALM`, `NEUTRAL`, `ACTIVE`, `HIGH_LOAD`).

## Project Structure

- `config.py` - Hardware parameters, frequency bands, Z-score thresholds, and smoothing constants.
- `dsp_pipelines.py` - Two selectable continuous denoisers: `SubspaceASRProcessor` (time-domain IIR + PCA covariance subspace attenuation) and `BeamformerWienerProcessor` (frequency-domain spatial beamformer + spectral Wiener filter).
- `eeg_sources.py` - Live Lab Streaming Layer (`LiveLSLSource`) and offline synthetic generator (`SimulatedMuseSource`).
- `state_engine.py` - 25-second personal baseline calibration, log-ratio Z-score computation, EMG freeze guard, and hysteresis state transitions.
- `widgets.py` - Custom Qt breakdown bar and UI theme stylesheet.
- `studio_app.py` - PyQtGraph dashboard with live raw/cleaned EEG, Welch PSD, relative band power, state timeline, and CSV session logging.
- `main.py` - CLI entry point.

## Setup

```bash
pip install -r requirements.txt
```

Note: `PyQt6` can be substituted for `PyQt5` if preferred.

## Running the Monitor

### Live Mode (with Muse-02)
1. Start an LSL EEG stream from the headband using **BlueMuse** (Windows) or `muselsl stream` (Linux/macOS).
2. Launch the application:
   ```bash
   python main.py
   ```
3. Sit relaxed with eyes open during the 25-second calibration phase until the personal baseline locks in.

### Offline Simulator Mode (No Headband Required)
```bash
python main.py --sim
```

Use the simulator toolbar to switch between `NEUTRAL`, `CALM`, and `ACTIVE` synthetic states or inject eye-blink and jaw-clench artifacts.

## State Classification Logic

On each update, a 2-second Welch PSD computes global Alpha (8-13 Hz), Beta (13-30 Hz), and frontal Theta (4-8 Hz on `AF7`/`AF8`):

- `relax_ratio = log10(Alpha / Beta)`
- `load_ratio = log10(Frontal_Theta / Alpha)`

Both features are standardized against the user's personal baseline `(mu, sigma)` and blended into a single signed score:

`z_combined = 0.85 * z_relax - 0.15 * max(z_load, 0)`

| State | Entry Threshold |
| :--- | :--- |
| `MEDITATING` | `> +1.25σ` |
| `CALM` | `+0.65σ` to `+1.25σ` |
| `NEUTRAL` | `-0.50σ` to `+0.65σ` |
| `ACTIVE` | `-1.10σ` to `-0.50σ` |
| `HIGH_LOAD` | `< -1.10σ` |

A `0.20σ` hysteresis exit margin and a 2.0-second EMA time constant reduce boundary flicker. During flagged blink or high-Gamma (>22%) EMG bursts, state updates hold steady while raw and cleaned EEG buffers continue uninterrupted.
