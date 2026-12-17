"""Real-time EEG denoising pipelines for 4-channel Muse-02 data."""

import numpy as np
from scipy import signal

from config import NUM_CHANNELS, POWERLINE_HZ, SAMPLE_RATE_HZ


class SubspaceASRProcessor:
    """Time-domain continuous denoiser.

    Applies stateful IIR notch and 1-45 Hz bandpass filtering, then attenuates
    high-variance artifact subspaces (blinks/ECG) via PCA covariance decomposition
    and suppresses low-autocorrelation high-frequency components (EMG).
    """

    def __init__(self, fs: int = SAMPLE_RATE_HZ, n_channels: int = NUM_CHANNELS):
        self.fs = fs
        self.n_channels = n_channels

        notch_b, notch_a = signal.iirnotch(POWERLINE_HZ, Q=30.0, fs=fs)
        self.sos_notch = signal.tf2sos(notch_b, notch_a)
        self.zi_notch = np.stack(
            [signal.sosfilt_zi(self.sos_notch) for _ in range(n_channels)],
            axis=1,
        )

        self.sos_bandpass = signal.butter(
            4, [1.0, 45.0], btype="bandpass", fs=fs, output="sos"
        )
        self.zi_bandpass = np.stack(
            [signal.sosfilt_zi(self.sos_bandpass) for _ in range(n_channels)],
            axis=1,
        )

        self.reference_cov = np.eye(n_channels) * 150.0
        self.running_cov = np.eye(n_channels) * 150.0

    def process(self, raw_chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Denoise an incoming EEG chunk.
        """
        filtered = np.nan_to_num(np.copy(raw_chunk), nan=0.0)
        for ch_idx in range(self.n_channels):
            filtered[:, ch_idx], self.zi_notch[:, ch_idx, :] = signal.sosfilt(
                self.sos_notch,
                filtered[:, ch_idx],
                zi=self.zi_notch[:, ch_idx, :],
            )
            filtered[:, ch_idx], self.zi_bandpass[:, ch_idx, :] = signal.sosfilt(
                self.sos_bandpass,
                filtered[:, ch_idx],
                zi=self.zi_bandpass[:, ch_idx, :],
            )

        if filtered.shape[0] < 4:
            return filtered, np.mean(filtered, axis=1)

        chunk_cov = np.cov(filtered, rowvar=False) + 1e-6 * np.eye(self.n_channels)
        self.running_cov = 0.92 * self.running_cov + 0.08 * chunk_cov

        eigvals, eigvecs = np.linalg.eigh(self.running_cov)
        eigvals = np.maximum(eigvals, 1e-6)

        projected = filtered @ eigvecs
        ref_variances = np.diag(eigvecs.T @ self.reference_cov @ eigvecs)
        variance_limit = 3.5 * np.maximum(ref_variances, 50.0)

        component_gains = np.ones(self.n_channels)
        for comp_idx in range(self.n_channels):
            if eigvals[comp_idx] > variance_limit[comp_idx]:
                component_gains[comp_idx] = np.sqrt(
                    variance_limit[comp_idx] / eigvals[comp_idx]
                )

            comp_signal = projected[:, comp_idx]
            if len(comp_signal) > 2 and np.std(comp_signal) > 1e-4:
                lag1_corr = np.corrcoef(comp_signal[:-1], comp_signal[1:])[0, 1]
                if lag1_corr < 0.35:
                    component_gains[comp_idx] *= max(0.15, lag1_corr + 0.2)

        if np.all(component_gains > 0.85):
            self.reference_cov = 0.99 * self.reference_cov + 0.01 * chunk_cov

        reconstruction_matrix = eigvecs @ np.diag(component_gains) @ eigvecs.T
        clean_4ch = filtered @ reconstruction_matrix
        clean_fused = np.mean(clean_4ch, axis=1)
        return clean_4ch, clean_fused


class BeamformerWienerProcessor:
    """Frequency-domain spatial beamformer and spectral Wiener filter.
    """

    def __init__(
        self,
        fs: int = SAMPLE_RATE_HZ,
        n_channels: int = NUM_CHANNELS,
        nfft: int = 256,
    ):
        self.fs = fs
        self.n_channels = n_channels
        self.nfft = nfft
        self.freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)

        self.sos_highpass = signal.butter(2, 1.0, btype="highpass", fs=fs, output="sos")
        self.zi_highpass = np.stack(
            [signal.sosfilt_zi(self.sos_highpass) for _ in range(n_channels)],
            axis=1,
        )

        self.ring_buffer = np.zeros((nfft, n_channels))
        self.window = signal.windows.tukey(nfft, alpha=0.25)
        self.edge_pad = 24

        # Spatial steering vectors: frontal cortical target vs. mastoid noise mode
        target_vec = np.array([0.30, 0.70, 0.70, 0.30], dtype=float)
        self.signal_steering = target_vec / np.linalg.norm(target_vec)

        mastoid_vec = np.array([0.70, -0.20, 0.20, -0.70], dtype=float)
        mastoid_vec -= np.dot(mastoid_vec, self.signal_steering) * self.signal_steering
        self.noise_steering = mastoid_vec / np.linalg.norm(mastoid_vec)
        self.noise_null_proj = np.eye(n_channels) - np.outer(
            self.noise_steering, self.noise_steering
        )

        self.signal_psd = np.ones(len(self.freqs)) * 50.0
        self.noise_psd = np.ones(len(self.freqs)) * 10.0
        self.spatial_noise_cov = np.eye(n_channels) * 25.0
        self.reg_eps = 1e-2

    def process(self, raw_chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Denoise an incoming EEG chunk in the frequency domain.
        """
        highpassed = np.nan_to_num(np.copy(raw_chunk), nan=0.0)
        for ch_idx in range(self.n_channels):
            highpassed[:, ch_idx], self.zi_highpass[:, ch_idx, :] = signal.sosfilt(
                self.sos_highpass,
                highpassed[:, ch_idx],
                zi=self.zi_highpass[:, ch_idx, :],
            )

        max_step = self.nfft - self.edge_pad - 1
        if highpassed.shape[0] > max_step:
            highpassed = highpassed[-max_step:, :]
        n_new = highpassed.shape[0]

        self.ring_buffer = np.roll(self.ring_buffer, -n_new, axis=0)
        self.ring_buffer[-n_new:, :] = highpassed

        centered = self.ring_buffer - np.mean(self.ring_buffer, axis=0)
        spectrum_4ch = np.fft.rfft(centered * self.window[:, None], axis=0)

        # Update spatial noise covariance from high-frequency (32-48 Hz) bins
        hf_mask = (self.freqs > 32.0) & (self.freqs < 48.0)
        if np.any(hf_mask):
            hf_spec = spectrum_4ch[hf_mask, :]
            hf_cov = (hf_spec.conj().T @ hf_spec).real / hf_spec.shape[0]
            self.spatial_noise_cov = (
                0.90 * self.spatial_noise_cov
                + 0.10 * (hf_cov + 5.0 * np.eye(self.n_channels))
            )

        # Regularized pseudoinverse of spatial noise covariance
        eigvals, eigvecs = np.linalg.eigh(self.spatial_noise_cov)
        dyn_eps = max(self.reg_eps, 0.15 * np.max(eigvals))
        inv_eigvals = np.where(eigvals > dyn_eps, 1.0 / eigvals, 0.0)
        noise_cov_pinv = eigvecs @ np.diag(inv_eigvals) @ eigvecs.T

        raw_weights = noise_cov_pinv @ self.signal_steering
        beam_weights = raw_weights / (np.sum(np.abs(raw_weights)) + 1e-9)

        beam_spec = spectrum_4ch @ beam_weights
        noise_ref_spec = spectrum_4ch @ self.noise_steering

        # Spectral Wiener gain H_opt(f)
        inst_signal_pwr = np.abs(beam_spec) ** 2
        inst_noise_pwr = 0.20 * (np.abs(noise_ref_spec) ** 2)
        self.noise_psd = 0.88 * self.noise_psd + 0.12 * inst_noise_pwr
        self.signal_psd = 0.85 * self.signal_psd + 0.15 * np.maximum(
            inst_signal_pwr - self.noise_psd, 0.20 * inst_signal_pwr
        )

        passband_mask = np.ones_like(self.freqs, dtype=complex)
        stopband = (
            (np.abs(self.freqs - POWERLINE_HZ) < 2.0)
            | (self.freqs < 1.0)
            | (self.freqs > 45.0)
        )
        passband_mask[stopband] = 0.0

        wiener_gain = np.where(
            np.abs(passband_mask) > self.reg_eps,
            (self.signal_psd * np.conj(passband_mask))
            / (self.signal_psd * (np.abs(passband_mask) ** 2) + self.noise_psd + 1e-9),
            0.0,
        )

        clean_fused_spec = wiener_gain * beam_spec
        clean_4ch_spec = (spectrum_4ch @ self.noise_null_proj) * wiener_gain[:, None]

        # Extract the newest segment from the flat interior of the Tukey window
        extract_start = self.nfft - self.edge_pad - n_new
        extract_end = self.nfft - self.edge_pad
        clean_fused = np.fft.irfft(clean_fused_spec, n=self.nfft)[extract_start:extract_end]
        clean_4ch = np.fft.irfft(clean_4ch_spec, n=self.nfft, axis=0)[extract_start:extract_end, :]
        return clean_4ch, clean_fused
