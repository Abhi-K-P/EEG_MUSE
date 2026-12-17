import time
import numpy as np

from config import (
    ACTIVE_THRESH,
    ALPHA_IDX,
    BETA_IDX,
    CALIBRATION_DURATION_SEC,
    CALM_THRESH,
    EMG_GAMMA_PCT_LIMIT,
    GAMMA_IDX,
    HIGH_LOAD_THRESH,
    HYSTERESIS_MARGIN,
    LOAD_WEIGHT,
    MEDITATING_THRESH,
    MIN_BASELINE_STD,
    RELAX_WEIGHT,
    STATE_SMOOTH_TAU_SEC,
)

STATE_DISPLAY = {
    "MEDITATING": ("DEEP CALM / MEDITATING", "#2ea06f"),
    "CALM":       ("CALM / RELAXED", "#3cb371"),
    "NEUTRAL":    ("NEUTRAL / RESTING", "#4aa3df"),
    "ACTIVE":     ("ACTIVE / FOCUSED", "#d9922b"),
    "HIGH_LOAD":  ("HIGHLY ACTIVE / COGNITIVE LOAD", "#d9534f"),
}


class NeuroStateEngine:
    """Computes baseline-normalized relaxation/load Z-scores with hysteresis."""

    def __init__(self, cal_duration_sec: float = CALIBRATION_DURATION_SEC):
        self.cal_duration_sec = cal_duration_sec
        self.reset_all()

    def reset_all(self) -> None:
        self.calibrated = False
        self.cal_elapsed_sec = 0.0
        self.last_update_time = time.time()

        self.cal_relax_samples: list[float] = []
        self.cal_load_samples: list[float] = []
        self.cal_psd_frames: list[np.ndarray] = []
        self.cal_rel_band_frames: list[np.ndarray] = []

        self.mu_relax, self.sd_relax = 0.0, 0.25
        self.mu_load, self.sd_load = 0.0, 0.25
        self.baseline_psd_db: np.ndarray | None = None
        self.baseline_rel_bands = np.full(5, 20.0)

        self.z_relax_ema = 0.0
        self.z_load_ema = 0.0
        self.z_state_ema = 0.0
        self.current_state = "NEUTRAL"
        self.reset_session_stats()

    def reset_session_stats(self) -> None:
        self.sec_calm = 0.0
        self.sec_neutral = 0.0
        self.sec_active = 0.0

    def finalize_calibration(self) -> bool:
        if len(self.cal_relax_samples) < 15:
            return False

        self.mu_relax = float(np.mean(self.cal_relax_samples))
        self.sd_relax = max(float(np.std(self.cal_relax_samples)), MIN_BASELINE_STD)
        self.mu_load = float(np.mean(self.cal_load_samples))
        self.sd_load = max(float(np.std(self.cal_load_samples)), MIN_BASELINE_STD)

        self.baseline_psd_db = np.mean(self.cal_psd_frames, axis=0)
        self.baseline_rel_bands = np.mean(self.cal_rel_band_frames, axis=0)

        self.z_relax_ema = 0.0
        self.z_load_ema = 0.0
        self.z_state_ema = 0.0
        self.current_state = "NEUTRAL"
        self.reset_session_stats()
        self.calibrated = True
        return True

    def get_percentages(self) -> tuple[float, float, float]:
        total_sec = self.sec_calm + self.sec_neutral + self.sec_active
        if total_sec < 0.05:
            return 0.0, 100.0, 0.0
        return (
            (self.sec_calm / total_sec) * 100.0,
            (self.sec_neutral / total_sec) * 100.0,
            (self.sec_active / total_sec) * 100.0,
        )

    @staticmethod
    def _classify_raw_score(state_z: float) -> str:
        if state_z > MEDITATING_THRESH:
            return "MEDITATING"
        if state_z > CALM_THRESH:
            return "CALM"
        if state_z < HIGH_LOAD_THRESH:
            return "HIGH_LOAD"
        if state_z < ACTIVE_THRESH:
            return "ACTIVE"
        return "NEUTRAL"

    def _apply_hysteresis(self, state_z: float) -> str:
        state = self.current_state
        margin = HYSTERESIS_MARGIN

        if state == "MEDITATING":
            if state_z < MEDITATING_THRESH - margin:
                return self._classify_raw_score(state_z)
            return state

        if state == "CALM":
            if state_z > MEDITATING_THRESH:
                return "MEDITATING"
            if state_z < CALM_THRESH - margin:
                return self._classify_raw_score(state_z)
            return state

        if state == "HIGH_LOAD":
            if state_z > HIGH_LOAD_THRESH + margin:
                return self._classify_raw_score(state_z)
            return state

        if state == "ACTIVE":
            if state_z < HIGH_LOAD_THRESH:
                return "HIGH_LOAD"
            if state_z > ACTIVE_THRESH + margin:
                return self._classify_raw_score(state_z)
            return state

        # NEUTRAL enters outer states directly at the nominal thresholds
        return self._classify_raw_score(state_z)

    def update(
        self,
        band_powers: np.ndarray,
        frontal_theta_power: float,
        psd_db: np.ndarray,
        rel_band_pcts: np.ndarray,
        is_artifact: bool,
    ) -> tuple[str, str, str]:
        now = time.time()
        dt = min(now - self.last_update_time, 0.2)
        self.last_update_time = now

        alpha_power = float(band_powers[ALPHA_IDX])
        beta_power = float(band_powers[BETA_IDX])

        relax_ratio = float(np.log10((alpha_power + 1e-6) / (beta_power + 1e-6)))
        load_ratio = float(np.log10((frontal_theta_power + 1e-6) / (alpha_power + 1e-6)))

        if not self.calibrated:
            if not is_artifact:
                self.cal_elapsed_sec += dt
                # Skip first 1.5 s while IIR filters settle
                if self.cal_elapsed_sec >= 1.5:
                    self.cal_relax_samples.append(relax_ratio)
                    self.cal_load_samples.append(load_ratio)
                    self.cal_psd_frames.append(psd_db.copy())
                    self.cal_rel_band_frames.append(rel_band_pcts.copy())

            if self.cal_elapsed_sec >= self.cal_duration_sec:
                self.finalize_calibration()
            else:
                remaining = max(0.0, self.cal_duration_sec - self.cal_elapsed_sec)
                if is_artifact:
                    return (
                        "CALIBRATING",
                        f"CALIBRATION PAUSED (HOLD STILL) - {remaining:04.1f}s",
                        "#d9534f",
                    )
                return (
                    "CALIBRATING",
                    f"CALIBRATING PERSONAL BASELINE (SIT RELAXED, EYES OPEN) - {remaining:04.1f}s",
                    "#4aa3df",
                )

        # Freeze EMA updates during blink/jaw EMG bursts while keeping recordings continuous
        gamma_pct = float(rel_band_pcts[GAMMA_IDX])
        is_emg_burst = is_artifact or (gamma_pct > EMG_GAMMA_PCT_LIMIT)
        if is_emg_burst:
            alpha_ema = 0.0
        else:
            alpha_ema = float(1.0 - np.exp(-dt / STATE_SMOOTH_TAU_SEC))

        z_relax = float(np.clip((relax_ratio - self.mu_relax) / self.sd_relax, -3.5, 3.5))
        z_load = float(np.clip((load_ratio - self.mu_load) / self.sd_load, -3.5, 3.5))
        z_combined = float(
            np.clip(RELAX_WEIGHT * z_relax - LOAD_WEIGHT * max(z_load, 0.0), -3.0, 3.0)
        )

        self.z_relax_ema = (1.0 - alpha_ema) * self.z_relax_ema + alpha_ema * z_relax
        self.z_load_ema = (1.0 - alpha_ema) * self.z_load_ema + alpha_ema * z_load
        self.z_state_ema = (1.0 - alpha_ema) * self.z_state_ema + alpha_ema * z_combined

        self.current_state = self._apply_hysteresis(self.z_state_ema)

        if self.current_state in ("MEDITATING", "CALM"):
            self.sec_calm += dt
        elif self.current_state in ("ACTIVE", "HIGH_LOAD"):
            self.sec_active += dt
        else:
            self.sec_neutral += dt

        label, color = STATE_DISPLAY[self.current_state]
        return self.current_state, f"{label}  ({self.z_state_ema:+.2f}σ)", color
