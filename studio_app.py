import csv
import time
from collections import deque
from datetime import datetime

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
from scipy import signal

from config import (
    ACTIVE_THRESH,
    CALIBRATION_DURATION_SEC,
    CALM_THRESH,
    CHANNEL_NAMES,
    DSP_BEAMFORMER_WIENER,
    DSP_SUBSPACE_ASR,
    FREQUENCY_BANDS,
    FRONTAL_CHANNEL_SLICE,
    FRONTAL_PTP_ARTIFACT_UV,
    MEAN_RMS_ARTIFACT_UV,
    NUM_CHANNELS,
    PSD_WINDOW_SEC,
    TIMELINE_WINDOW_SEC,
    UI_REFRESH_MS,
    WAVEFORM_WINDOW_SEC,
)
from dsp_pipelines import BeamformerWienerProcessor, SubspaceASRProcessor
from eeg_sources import SimulatedMuseSource
from state_engine import NeuroStateEngine
from widgets import (
    ALIGN_CENTER,
    APP_STYLESHEET,
    DASH_LINE,
    DOT_LINE,
    SessionBreakdownBar,
)


def format_mmss(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes:02d}:{secs:02d}"


class MuseNeuroStudio(QtWidgets.QMainWindow):

    def __init__(self, source, cal_duration_sec: float = CALIBRATION_DURATION_SEC):
        super().__init__()
        self.source = source
        self.fs = source.fs
        self.session_start = time.time()

        self.dsp_processors = {
            DSP_SUBSPACE_ASR: SubspaceASRProcessor(fs=self.fs),
            DSP_BEAMFORMER_WIENER: BeamformerWienerProcessor(fs=self.fs),
        }
        self.dsp_mode = DSP_SUBSPACE_ASR
        self.engine = NeuroStateEngine(cal_duration_sec=cal_duration_sec)

        # Rolling signal buffers stored as (n_channels, n_samples) for fast slicing
        self.wave_samples = int(self.fs * WAVEFORM_WINDOW_SEC)
        self.psd_samples = int(self.fs * PSD_WINDOW_SEC)
        self.wave_time_axis = np.linspace(-WAVEFORM_WINDOW_SEC, 0.0, self.wave_samples)

        self.raw_4ch_buf = np.zeros((NUM_CHANNELS, self.wave_samples))
        self.clean_4ch_buf = np.zeros((NUM_CHANNELS, self.wave_samples))
        self.clean_fused_buf = np.zeros(self.wave_samples)
        self.rel_bands_ema = np.full(len(FREQUENCY_BANDS), 20.0)

        # Scrolling state timeline history
        self.hist_time = deque(maxlen=2500)
        self.hist_state = deque(maxlen=2500)
        self.hist_relax = deque(maxlen=2500)
        self.hist_load = deque(maxlen=2500)

        # CSV recording state
        self.is_recording = False
        self.csv_file = None
        self.csv_writer = None

        self._build_ui()

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self._update_loop)
        self.timer.start(UI_REFRESH_MS)

    def _build_ui(self) -> None:
        self.setWindowTitle(f"Muse-02 Mental State Monitor | Source: {self.source.name}")
        self.resize(1480, 900)
        self.setStyleSheet(APP_STYLESHEET)

        pg.setConfigOptions(antialias=True, background="#11161d", foreground="#c9d2de")

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root_layout = QtWidgets.QVBoxLayout(central)
        root_layout.setSpacing(8)
        root_layout.setContentsMargins(10, 8, 10, 8)

        root_layout.addLayout(self._build_top_bar())
        if isinstance(self.source, SimulatedMuseSource):
            root_layout.addLayout(self._build_simulator_bar())
        root_layout.addWidget(self._build_state_banner())
        root_layout.addWidget(self._build_summary_panel())
        root_layout.addLayout(self._build_plot_grid(), stretch=1)

    def _build_top_bar(self) -> QtWidgets.QHBoxLayout:
        top_bar = QtWidgets.QHBoxLayout()

        self.contact_badges = {}
        top_bar.addWidget(QtWidgets.QLabel("<b>Fit:</b>"))
        for ch_name in CHANNEL_NAMES:
            badge = QtWidgets.QLabel(f" {ch_name} ")
            badge.setAlignment(ALIGN_CENTER)
            badge.setFixedWidth(54)
            badge.setStyleSheet(
                "background-color: #2f3947; border-radius: 10px; padding: 3px; font-weight: bold;"
            )
            self.contact_badges[ch_name] = badge
            top_bar.addWidget(badge)

        self.artifact_badge = QtWidgets.QLabel(" SIGNAL CLEAN ")
        self.artifact_badge.setStyleSheet(
            "background-color: #164b35; color: #5bd6a2; border-radius: 5px; "
            "padding: 4px 10px; font-weight: bold;"
        )
        top_bar.addSpacing(8)
        top_bar.addWidget(self.artifact_badge)
        top_bar.addStretch()

        top_bar.addWidget(QtWidgets.QLabel("<b>DSP Pipeline:</b>"))
        self.dsp_combo = QtWidgets.QComboBox()
        self.dsp_combo.addItems([DSP_SUBSPACE_ASR, DSP_BEAMFORMER_WIENER])
        self.dsp_combo.currentTextChanged.connect(self._on_dsp_changed)
        top_bar.addWidget(self.dsp_combo)

        btn_recalibrate = QtWidgets.QPushButton(
            f"Recalibrate ({int(self.engine.cal_duration_sec)}s)"
        )
        btn_recalibrate.clicked.connect(self._start_calibration)
        top_bar.addWidget(btn_recalibrate)

        btn_finish_cal = QtWidgets.QPushButton("Finish Cal Early")
        btn_finish_cal.clicked.connect(self._finish_calibration_early)
        top_bar.addWidget(btn_finish_cal)

        btn_reset_stats = QtWidgets.QPushButton("Reset Session %")
        btn_reset_stats.clicked.connect(self._reset_session_stats)
        top_bar.addWidget(btn_reset_stats)

        self.btn_record = QtWidgets.QPushButton("Record CSV")
        self.btn_record.setStyleSheet("QPushButton { border-color: #d9534f; color: #f2a2a0; }")
        self.btn_record.clicked.connect(self._toggle_recording)
        top_bar.addWidget(self.btn_record)

        return top_bar

    def _build_simulator_bar(self) -> QtWidgets.QHBoxLayout:
        sim_bar = QtWidgets.QHBoxLayout()
        sim_bar.addWidget(QtWidgets.QLabel("<b style='color:#d9922b;'>OFFLINE SIMULATOR:</b>"))

        for target_state in ("NEUTRAL", "CALM", "ACTIVE"):
            sim_btn = QtWidgets.QPushButton(f"Simulate: {target_state}")
            sim_btn.clicked.connect(
                lambda _checked=False, s=target_state: setattr(self.source, "sim_state", s)
            )
            sim_bar.addWidget(sim_btn)

        btn_blink = QtWidgets.QPushButton("Inject Eye Blink")
        btn_blink.clicked.connect(
            lambda: setattr(self.source, "inject_blink_until", time.time() + 0.35)
        )
        btn_emg = QtWidgets.QPushButton("Inject Jaw Clench (EMG)")
        btn_emg.clicked.connect(
            lambda: setattr(self.source, "inject_emg_until", time.time() + 1.20)
        )

        sim_bar.addWidget(btn_blink)
        sim_bar.addWidget(btn_emg)
        sim_bar.addStretch()
        return sim_bar

    def _build_state_banner(self) -> QtWidgets.QLabel:
        self.state_banner = QtWidgets.QLabel("CALIBRATING PERSONAL BASELINE...")
        self.state_banner.setAlignment(ALIGN_CENTER)
        self.state_banner.setFixedHeight(40)
        self.state_banner.setStyleSheet(
            "background-color: #222933; color: #4aa3df; font-size: 17px; font-weight: bold; "
            "border-radius: 6px; border: 2px solid #4aa3df;"
        )
        return self.state_banner

    def _build_summary_panel(self) -> QtWidgets.QFrame:
        summary_frame = QtWidgets.QFrame()
        summary_frame.setStyleSheet(
            "QFrame { background-color: #11161d; border: 1px solid #26303d; border-radius: 6px; }"
        )
        layout = QtWidgets.QVBoxLayout(summary_frame)
        layout.setContentsMargins(12, 6, 12, 8)
        layout.setSpacing(5)

        labels_row = QtWidgets.QHBoxLayout()
        self.lbl_calm = QtWidgets.QLabel("CALM: 0.0% (00:00)")
        self.lbl_calm.setStyleSheet("color: #2ea06f; font-size: 13px; font-weight: bold; border: none;")

        self.lbl_neutral = QtWidgets.QLabel("NEUTRAL: 100.0% (00:00)")
        self.lbl_neutral.setAlignment(ALIGN_CENTER)
        self.lbl_neutral.setStyleSheet("color: #4aa3df; font-size: 13px; font-weight: bold; border: none;")

        self.lbl_active = QtWidgets.QLabel("ACTIVE: 0.0% (00:00)")
        self.lbl_active.setStyleSheet("color: #d9922b; font-size: 13px; font-weight: bold; border: none;")

        labels_row.addWidget(self.lbl_calm)
        labels_row.addStretch()
        labels_row.addWidget(self.lbl_neutral)
        labels_row.addStretch()
        labels_row.addWidget(self.lbl_active)
        layout.addLayout(labels_row)

        self.breakdown_bar = SessionBreakdownBar()
        layout.addWidget(self.breakdown_bar)
        return summary_frame

    def _build_plot_grid(self) -> QtWidgets.QGridLayout:
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(10)

        # 1. Raw vs. cleaned waveform
        self.plot_eeg = pg.PlotWidget(title="Raw Frontal EEG (Red) vs. Cleaned EEG (White)")
        self.plot_eeg.setLabel("left", "Amplitude", units="uV")
        self.plot_eeg.setLabel("bottom", "Time", units="s")
        self.plot_eeg.setYRange(-120, 120)
        self.plot_eeg.showGrid(x=True, y=True, alpha=0.2)
        self.curve_raw = self.plot_eeg.plot(
            self.wave_time_axis, np.zeros(self.wave_samples), pen=pg.mkPen("#d9534f", width=1.1)
        )
        self.curve_clean = self.plot_eeg.plot(
            self.wave_time_axis, np.zeros(self.wave_samples), pen=pg.mkPen("#f0f4f8", width=1.8)
        )
        grid.addWidget(self.plot_eeg, 0, 0)

        # 2. Live Welch power spectrum
        self.plot_psd = pg.PlotWidget(title="Live Power Spectrum (1-45 Hz) | Dashed = Personal Baseline")
        self.plot_psd.setLabel("left", "Power (dB uV^2/Hz)")
        self.plot_psd.setLabel("bottom", "Frequency (Hz)")
        self.plot_psd.setXRange(1, 45)
        self.plot_psd.setYRange(-15, 35)
        self.plot_psd.showGrid(x=True, y=True, alpha=0.2)

        for band_name, low_hz, high_hz, color in FREQUENCY_BANDS:
            band_color = pg.mkColor(color)
            band_color.setAlpha(30)
            region = pg.LinearRegionItem(
                [low_hz, high_hz], movable=False, brush=pg.mkBrush(band_color), pen=pg.mkPen(None)
            )
            self.plot_psd.addItem(region)
            label_item = pg.TextItem(band_name, color=color, anchor=(0.5, 0))
            label_item.setPos((low_hz + high_hz) / 2.0, 33)
            self.plot_psd.addItem(label_item)

        self.curve_psd_base = self.plot_psd.plot(
            pen=pg.mkPen("#ffffff", width=1.5, style=DASH_LINE)
        )
        self.curve_psd_live = self.plot_psd.plot(
            pen=pg.mkPen("#4aa3df", width=2.2),
            fillLevel=-15,
            brush=pg.mkBrush(74, 163, 223, 45),
        )
        grid.addWidget(self.plot_psd, 0, 1)

        # 3. Relative band power bars
        self.plot_bars = pg.PlotWidget(title="Relative Band Power (%) | Dashed Ticks = Personal Baseline")
        self.plot_bars.setLabel("left", "Relative Power (%)")
        self.plot_bars.setYRange(0, 70)
        self.plot_bars.showGrid(y=True, alpha=0.2)

        band_axis = self.plot_bars.getAxis("bottom")
        band_ticks = [
            (idx, f"{name}\n{int(lo)}-{int(hi)}Hz")
            for idx, (name, lo, hi, _) in enumerate(FREQUENCY_BANDS)
        ]
        band_axis.setTicks([band_ticks])

        self.bar_x = np.arange(len(FREQUENCY_BANDS))
        self.bar_item = pg.BarGraphItem(
            x=self.bar_x,
            height=self.rel_bands_ema,
            width=0.58,
            brushes=[pg.mkBrush(band[3]) for band in FREQUENCY_BANDS],
        )
        self.plot_bars.addItem(self.bar_item)

        self.baseline_tick_curves = []
        for idx in range(len(FREQUENCY_BANDS)):
            tick_curve = self.plot_bars.plot(
                [idx - 0.35, idx + 0.35],
                [20.0, 20.0],
                pen=pg.mkPen("#ffffff", width=2.0, style=DASH_LINE),
            )
            tick_curve.setVisible(False)
            self.baseline_tick_curves.append(tick_curve)
        grid.addWidget(self.plot_bars, 1, 0)

        # 4. Scrolling Z-score state timeline
        self.plot_state = pg.PlotWidget(title="Live State Timeline (+σ Calm/Meditating | -σ Active/Load)")
        self.plot_state.setLabel("left", "Shift vs. Baseline (σ)")
        self.plot_state.setLabel("bottom", "Session Time", units="s")
        self.plot_state.setYRange(-3.0, 3.0)
        self.plot_state.showGrid(x=True, y=True, alpha=0.2)

        calm_zone = pg.LinearRegionItem(
            [CALM_THRESH, 3.0],
            orientation="horizontal",
            movable=False,
            brush=pg.mkBrush(46, 160, 111, 28),
            pen=pg.mkPen(None),
        )
        active_zone = pg.LinearRegionItem(
            [-3.0, ACTIVE_THRESH],
            orientation="horizontal",
            movable=False,
            brush=pg.mkBrush(217, 146, 43, 28),
            pen=pg.mkPen(None),
        )
        self.plot_state.addItem(calm_zone)
        self.plot_state.addItem(active_zone)
        self.plot_state.addLine(y=0.0, pen=pg.mkPen("#6b7888", width=1, style=DASH_LINE))
        self.plot_state.addLine(y=CALM_THRESH, pen=pg.mkPen("#2ea06f", width=1, style=DOT_LINE))
        self.plot_state.addLine(y=ACTIVE_THRESH, pen=pg.mkPen("#d9922b", width=1, style=DOT_LINE))

        self.plot_state.addLegend(offset=(10, 10))
        self.curve_state = self.plot_state.plot(
            pen=pg.mkPen("#ffffff", width=2.4), name="Detected State"
        )
        self.curve_relax = self.plot_state.plot(
            pen=pg.mkPen("#3cb371", width=1.3, style=DASH_LINE), name="Relax (Alpha/Beta)"
        )
        self.curve_load = self.plot_state.plot(
            pen=pg.mkPen("#d9922b", width=1.3, style=DOT_LINE), name="Load (-Theta/Alpha)"
        )
        grid.addWidget(self.plot_state, 1, 1)

        return grid

    def _on_dsp_changed(self, selected_mode: str) -> None:
        self.dsp_mode = selected_mode

    def _start_calibration(self) -> None:
        self.engine.reset_all()
        self.curve_psd_base.clear()
        for tick_curve in self.baseline_tick_curves:
            tick_curve.setVisible(False)
        self._update_summary_widgets()

    def _finish_calibration_early(self) -> None:
        if not self.engine.calibrated:
            if not self.engine.finalize_calibration():
                self.state_banner.setText("WAIT AT LEAST 3 SECONDS OF CLEAN DATA BEFORE SKIPPING")

    def _reset_session_stats(self) -> None:
        self.engine.reset_session_stats()
        self.hist_time.clear()
        self.hist_state.clear()
        self.hist_relax.clear()
        self.hist_load.clear()
        self.curve_state.clear()
        self.curve_relax.clear()
        self.curve_load.clear()
        self._update_summary_widgets()

    def _update_summary_widgets(self) -> None:
        calm_pct, neutral_pct, active_pct = self.engine.get_percentages()
        self.lbl_calm.setText(f"CALM: {calm_pct:4.1f}%  ({format_mmss(self.engine.sec_calm)})")
        self.lbl_neutral.setText(
            f"NEUTRAL: {neutral_pct:4.1f}%  ({format_mmss(self.engine.sec_neutral)})"
        )
        self.lbl_active.setText(
            f"ACTIVE: {active_pct:4.1f}%  ({format_mmss(self.engine.sec_active)})"
        )
        self.breakdown_bar.set_percentages(calm_pct, neutral_pct, active_pct)

    def _toggle_recording(self) -> None:
        if not self.is_recording:
            filename = f"muse_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            self.csv_file = open(filename, "w", newline="")
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow([
                "elapsed_sec", "detected_state", "dsp_mode", "artifact",
                "delta_pct", "theta_pct", "alpha_pct", "beta_pct", "gamma_pct",
                "z_relax", "z_load", "z_combined",
                "session_calm_pct", "session_neutral_pct", "session_active_pct",
            ])
            self.is_recording = True
            self.btn_record.setText(f"Stop Rec ({filename[-10:-4]})")
            self.btn_record.setStyleSheet(
                "QPushButton { background-color: #7c2626; border-color: #d9534f; color: white; }"
            )
            print(f"Recording session to {filename}")
        else:
            self.is_recording = False
            if self.csv_file:
                self.csv_file.close()
                self.csv_file = None
                self.csv_writer = None
            self.btn_record.setText("Record CSV")
            self.btn_record.setStyleSheet("QPushButton { border-color: #d9534f; color: #f2a2a0; }")
            print("Recording saved.")

    def _assess_signal_quality(self) -> bool:
        recent_1s = self.raw_4ch_buf[:, -self.fs:]
        centered = recent_1s - np.mean(recent_1s, axis=1, keepdims=True)
        rms_uv = np.sqrt(np.mean(centered ** 2, axis=1))
        ptp_uv = np.ptp(centered, axis=1)

        for idx, ch_name in enumerate(CHANNEL_NAMES):
            badge = self.contact_badges[ch_name]
            if 2.0 < rms_uv[idx] < 65.0 and ptp_uv[idx] < 300.0:
                badge.setStyleSheet(
                    "background-color: #164b35; color: #5bd6a2; border-radius: 10px; "
                    "padding: 3px; font-weight: bold;"
                )
            elif rms_uv[idx] <= 120.0:
                badge.setStyleSheet(
                    "background-color: #6b4512; color: #f0b857; border-radius: 10px; "
                    "padding: 3px; font-weight: bold;"
                )
            else:
                badge.setStyleSheet(
                    "background-color: #6e2323; color: #f28b88; border-radius: 10px; "
                    "padding: 3px; font-weight: bold;"
                )

        frontal_ptp_uv = float(np.max(ptp_uv[FRONTAL_CHANNEL_SLICE]))
        return bool(
            frontal_ptp_uv > FRONTAL_PTP_ARTIFACT_UV
            or np.mean(rms_uv) > MEAN_RMS_ARTIFACT_UV
        )

    def _update_loop(self) -> None:
        raw_chunk = self.source.pull()
        if raw_chunk is None or raw_chunk.shape[0] == 0:
            return

        # Process only the active DSP pipeline in 32-sample sub-chunks to minimize CPU load
        active_dsp = self.dsp_processors[self.dsp_mode]
        for start_idx in range(0, raw_chunk.shape[0], 32):
            sub_chunk = raw_chunk[start_idx:start_idx + 32]
            clean_4ch, clean_fused = active_dsp.process(sub_chunk)

            n_out = len(clean_fused)
            self.raw_4ch_buf = np.roll(self.raw_4ch_buf, -n_out, axis=1)
            self.raw_4ch_buf[:, -n_out:] = sub_chunk[-n_out:].T

            self.clean_4ch_buf = np.roll(self.clean_4ch_buf, -n_out, axis=1)
            self.clean_4ch_buf[:, -n_out:] = clean_4ch.T

            self.clean_fused_buf = np.roll(self.clean_fused_buf, -n_out)
            self.clean_fused_buf[-n_out:] = clean_fused

        is_artifact = self._assess_signal_quality()
        if is_artifact:
            self.artifact_badge.setText(" BLINK / EMG SUPPRESSED ")
            self.artifact_badge.setStyleSheet(
                "background-color: #6b4512; color: #f0b857; border-radius: 5px; "
                "padding: 4px 10px; font-weight: bold;"
            )
        else:
            self.artifact_badge.setText(" SIGNAL CLEAN ")
            self.artifact_badge.setStyleSheet(
                "background-color: #164b35; color: #5bd6a2; border-radius: 5px; "
                "padding: 4px 10px; font-weight: bold;"
            )

        # Update waveform plot
        frontal_raw = np.mean(self.raw_4ch_buf[FRONTAL_CHANNEL_SLICE, :], axis=0)
        frontal_raw = frontal_raw - np.mean(frontal_raw)
        self.curve_raw.setData(self.wave_time_axis, frontal_raw)
        self.curve_clean.setData(self.wave_time_axis, self.clean_fused_buf)

        # Compute Welch PSD on the latest 2-second window
        fused_segment = self.clean_fused_buf[-self.psd_samples:]
        freqs, psd = signal.welch(fused_segment, fs=self.fs, nperseg=min(512, len(fused_segment)))
        plot_mask = (freqs >= 1.0) & (freqs <= 45.0)
        plot_freqs = freqs[plot_mask]
        psd_db = 10.0 * np.log10(psd[plot_mask] + 1e-4)
        self.curve_psd_live.setData(plot_freqs, psd_db)

        # Compute global band powers and frontal Theta (AF7 + AF8)
        frontal_clean = np.mean(
            self.clean_4ch_buf[FRONTAL_CHANNEL_SLICE, -self.psd_samples:], axis=0
        )
        frontal_freqs, frontal_psd = signal.welch(
            frontal_clean, fs=self.fs, nperseg=min(512, len(frontal_clean))
        )
        freq_step = freqs[1] - freqs[0]

        band_powers = np.zeros(len(FREQUENCY_BANDS))
        for idx, (_, low_hz, high_hz, _) in enumerate(FREQUENCY_BANDS):
            band_mask = (freqs >= low_hz) & (freqs <= high_hz)
            band_powers[idx] = np.sum(psd[band_mask]) * freq_step

        theta_mask = (frontal_freqs >= 4.0) & (frontal_freqs <= 8.0)
        frontal_theta_power = float(
            np.sum(frontal_psd[theta_mask]) * (frontal_freqs[1] - frontal_freqs[0])
        )

        rel_band_pcts = (band_powers / (np.sum(band_powers) + 1e-9)) * 100.0
        self.rel_bands_ema = 0.82 * self.rel_bands_ema + 0.18 * rel_band_pcts
        self.bar_item.setOpts(height=self.rel_bands_ema)

        # Update mental state classifier
        state_code, status_text, banner_color = self.engine.update(
            band_powers, frontal_theta_power, psd_db, self.rel_bands_ema, is_artifact
        )
        self.state_banner.setText(status_text)
        self.state_banner.setStyleSheet(
            f"background-color: #222933; color: {banner_color}; font-size: 17px; "
            f"font-weight: bold; border-radius: 6px; border: 2px solid {banner_color};"
        )

        if not self.engine.calibrated:
            return

        elapsed_sec = time.time() - self.session_start
        if self.engine.baseline_psd_db is not None:
            self.curve_psd_base.setData(plot_freqs, self.engine.baseline_psd_db)
        for idx, tick_curve in enumerate(self.baseline_tick_curves):
            baseline_val = self.engine.baseline_rel_bands[idx]
            tick_curve.setData([idx - 0.35, idx + 0.35], [baseline_val, baseline_val])
            tick_curve.setVisible(True)

        self._update_summary_widgets()

        self.hist_time.append(elapsed_sec)
        self.hist_state.append(self.engine.z_state_ema)
        self.hist_relax.append(self.engine.z_relax_ema)
        self.hist_load.append(-self.engine.z_load_ema)

        time_arr = np.asarray(self.hist_time)
        self.curve_state.setData(time_arr, np.asarray(self.hist_state))
        self.curve_relax.setData(time_arr, np.asarray(self.hist_relax))
        self.curve_load.setData(time_arr, np.asarray(self.hist_load))
        self.plot_state.setXRange(
            max(0.0, elapsed_sec - TIMELINE_WINDOW_SEC),
            max(TIMELINE_WINDOW_SEC, elapsed_sec),
        )

        if self.is_recording and self.csv_writer is not None:
            calm_pct, neutral_pct, active_pct = self.engine.get_percentages()
            self.csv_writer.writerow([
                f"{elapsed_sec:.2f}",
                state_code,
                self.dsp_mode,
                int(is_artifact),
                *[f"{val:.2f}" for val in self.rel_bands_ema],
                f"{self.engine.z_relax_ema:.3f}",
                f"{self.engine.z_load_ema:.3f}",
                f"{self.engine.z_state_ema:.3f}",
                f"{calm_pct:.1f}",
                f"{neutral_pct:.1f}",
                f"{active_pct:.1f}",
            ])

    def closeEvent(self, event) -> None:
        if self.csv_file:
            self.csv_file.close()
        event.accept()
