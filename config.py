# Hardware and acquisition parameters
SAMPLE_RATE_HZ = 256
NUM_CHANNELS = 4
CHANNEL_NAMES = ["TP9", "AF7", "AF8", "TP10"]
FRONTAL_CHANNEL_SLICE = slice(1, 3)  # AF7 and AF8
POWERLINE_HZ = 50.0                  # Mains notch frequency (Hz), 50 Hz in Europe

# Rolling display and analysis windows
WAVEFORM_WINDOW_SEC = 4.0
PSD_WINDOW_SEC = 2.0                 # 2.0 s Welch window -> 0.5 Hz bin resolution
TIMELINE_WINDOW_SEC = 90.0
CALIBRATION_DURATION_SEC = 25.0
UI_REFRESH_MS = 40                   # ~25 Hz GUI refresh

# Frequency bands: (name, low_hz, high_hz, plot_color)
FREQUENCY_BANDS = [
    ("Delta", 1.0,  4.0,  "#8e6bbf"),
    ("Theta", 4.0,  8.0,  "#4a90d9"),
    ("Alpha", 8.0,  13.0, "#3cb371"),
    ("Beta",  13.0, 30.0, "#d4a72c"),
    ("Gamma", 30.0, 45.0, "#d9534f"),
]

DELTA_IDX = 0
THETA_IDX = 1
ALPHA_IDX = 2
BETA_IDX = 3
GAMMA_IDX = 4

# Personal baseline Z-score thresholds (balanced multi-subject preset)
MEDITATING_THRESH = 1.25      # Can vary depending on subject. Strict meditators can reach 1.5-2.0.
CALM_THRESH = 0.65
ACTIVE_THRESH = -0.50
HIGH_LOAD_THRESH = -1.10
HYSTERESIS_MARGIN = 0.20

# State smoothing and artifact protection
STATE_SMOOTH_TAU_SEC = 2.0
MIN_BASELINE_STD = 0.14
EMG_GAMMA_PCT_LIMIT = 22.0
FRONTAL_PTP_ARTIFACT_UV = 175.0
MEAN_RMS_ARTIFACT_UV = 85.0

# Combined state score weights: z = RELAX_WEIGHT * z_relax - LOAD_WEIGHT * max(z_load, 0)
RELAX_WEIGHT = 0.85
LOAD_WEIGHT = 0.15

# DSP pipeline identifiers
DSP_SUBSPACE_ASR = "Subspace ASR-Lite"
DSP_BEAMFORMER_WIENER = "Spatial Beamformer + Wiener"
