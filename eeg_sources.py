import time
import numpy as np

from config import NUM_CHANNELS, POWERLINE_HZ, SAMPLE_RATE_HZ


class LiveLSLSource:

    def __init__(self, timeout_sec: float = 8.0):
        from pylsl import StreamInlet, resolve_byprop

        print("Searching for Muse EEG LSL stream...")
        streams = resolve_byprop("type", "EEG", timeout=timeout_sec)
        if not streams:
            raise RuntimeError(
                "No EEG LSL stream found. Start BlueMuse or 'muselsl stream', "
                "or launch with --sim for offline testing."
            )

        self.inlet = StreamInlet(streams[0], max_chunklen=32)
        self.fs = int(self.inlet.info().nominal_srate()) or SAMPLE_RATE_HZ
        self.name = self.inlet.info().name()

    def pull(self) -> np.ndarray | None:
        """Return available samples as shape (n_samples, 4), or None if empty."""
        chunk, _ = self.inlet.pull_chunk(timeout=0.0, max_samples=256)
        if not chunk:
            return None
        return np.asarray(chunk, dtype=np.float64)[:, :NUM_CHANNELS]


class SimulatedMuseSource:
    def __init__(self, fs: int = SAMPLE_RATE_HZ):
        self.fs = fs
        self.name = "Simulated Muse-02"
        self.elapsed_t = 0.0
        self.last_pull_time = time.time()
        self.sim_state = "NEUTRAL"
        self.inject_blink_until = 0.0
        self.inject_emg_until = 0.0

    def pull(self) -> np.ndarray | None:
        now = time.time()
        dt = min(now - self.last_pull_time, 0.1)
        n_samples = int(dt * self.fs)
        if n_samples <= 0:
            return None
        self.last_pull_time = now

        t = self.elapsed_t + np.arange(n_samples) / self.fs
        self.elapsed_t += n_samples / self.fs

        if self.sim_state == "CALM":
            alpha_amp_uv, beta_amp_uv, theta_amp_uv = 26.0, 5.5, 9.0
        elif self.sim_state == "ACTIVE":
            alpha_amp_uv, beta_amp_uv, theta_amp_uv = 5.0, 18.0, 19.0
        else:
            alpha_amp_uv, beta_amp_uv, theta_amp_uv = 13.0, 11.0, 10.0

        delta_wave = 9.0 * np.sin(2 * np.pi * 2.2 * t)
        theta_wave = theta_amp_uv * np.sin(2 * np.pi * 6.0 * t + 0.4)
        alpha_wave = alpha_amp_uv * (
            np.sin(2 * np.pi * 10.2 * t) + 0.35 * np.sin(2 * np.pi * 9.5 * t + 1.1)
        )
        beta_wave = beta_amp_uv * (
            np.sin(2 * np.pi * 19.0 * t) + 0.60 * np.sin(2 * np.pi * 24.5 * t + 0.7)
        )
        gamma_wave = 3.0 * np.sin(2 * np.pi * 36.0 * t)
        mains_hum = 4.0 * np.sin(2 * np.pi * POWERLINE_HZ * t)

        channel_data = np.zeros((n_samples, NUM_CHANNELS), dtype=np.float64)
        alpha_spatial = [0.85, 1.00, 1.00, 0.85]
        theta_spatial = [0.55, 1.15, 1.15, 0.55]

        for ch_idx in range(NUM_CHANNELS):
            noise = np.random.normal(0.0, 4.5, n_samples)
            channel_data[:, ch_idx] = (
                800.0
                + delta_wave
                + theta_spatial[ch_idx] * theta_wave
                + alpha_spatial[ch_idx] * alpha_wave
                + beta_wave
                + gamma_wave
                + mains_hum
                + noise
            )

        if now < self.inject_blink_until:
            blink_pulse = 190.0 * np.exp(-0.5 * ((t - (self.elapsed_t - 0.15)) / 0.06) ** 2)
            channel_data[:, 1] += blink_pulse
            channel_data[:, 2] += blink_pulse

        if now < self.inject_emg_until:
            jaw_emg = np.random.normal(0.0, 55.0, n_samples)
            channel_data[:, 0] += jaw_emg
            channel_data[:, 3] -= 0.9 * jaw_emg

        return channel_data
