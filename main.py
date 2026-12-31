"""Desktop launcher for the live ASL stereo dashboard."""

from __future__ import annotations

import signal
import sys
from pathlib import Path

PROJECT_SRC = Path(__file__).resolve().parent / "src"
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

# On Windows, load MediaPipe's native bindings before Qt or the UI package.
if sys.platform == "win32" and __name__ == "__main__":
    import mediapipe  # noqa: F401

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QApplication

from ui import MainWindow


def main() -> int:
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    application = QApplication(sys.argv)
    if "--diagnostics" in sys.argv:
        from ui.attempt_diagnostics import DiagnosticWindow

        window = DiagnosticWindow()
    else:
        window = MainWindow()
    previous_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda signum, frame: window.close())
    # Periodically return to Python so Ctrl+C is serviced while Qt is idle.
    signal_timer = QTimer()
    signal_timer.timeout.connect(lambda: None)
    signal_timer.start(200)
    application.aboutToQuit.connect(window.close)
    try:
        window.show()
        QTimer.singleShot(0, window.start_pipeline)
        # Explicit app.quit() can bypass closeEvent. If close is vetoed, restore
        # the interactive dashboard until the next quit request. No join here.
        result = application.exec_()
        while not window.close():
            result = application.exec_()
        return result
    finally:
        signal_timer.stop()
        signal.signal(signal.SIGINT, previous_sigint)


if __name__ == "__main__":
    raise SystemExit(main())
