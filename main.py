import argparse
import sys

from pyqtgraph.Qt import QtWidgets

from config import CALIBRATION_DURATION_SEC, SAMPLE_RATE_HZ
from eeg_sources import LiveLSLSource, SimulatedMuseSource
from studio_app import MuseNeuroStudio


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time Muse-02 EEG mental state monitor (LSL)."
    )
    parser.add_argument(
        "--sim",
        action="store_true",
        help="Run with the built-in 4-channel EEG simulator instead of LSL.",
    )
    parser.add_argument(
        "--cal-sec",
        type=float,
        default=CALIBRATION_DURATION_SEC,
        help="Personal baseline calibration duration in seconds (default: 25).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = SimulatedMuseSource(SAMPLE_RATE_HZ) if args.sim else LiveLSLSource()

    app = QtWidgets.QApplication(sys.argv)
    window = MuseNeuroStudio(source, cal_duration_sec=args.cal_sec)
    window.show()

    exec_fn = getattr(app, "exec", None) or app.exec_
    sys.exit(exec_fn())


if __name__ == "__main__":
    main()
