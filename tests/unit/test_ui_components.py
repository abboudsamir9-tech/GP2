import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5.QtGui import QTextCursor
from PyQt5.QtWidgets import QApplication

from ui import PipelineWorker, RuntimeSettings, SettingsDialog, TranslationTicker, VideoWidget
from ui.qt_messages import map_telemetry


@pytest.fixture(scope="module")
def qt_application():
    application = QApplication.instance() or QApplication([])
    yield application


def test_translation_ticker_suppresses_immediate_duplicate(qt_application) -> None:
    ticker = TranslationTicker(clock=lambda: 10.0, silence_interval_s=1.5)

    assert ticker.add_gloss("HELLO") is True
    assert ticker.add_gloss("HELLO") is False

    assert ticker.glosses == ("HELLO",)
    assert ticker.text == "HELLO"


@pytest.mark.parametrize("mode", [QTextCursor.MoveAnchor, QTextCursor.KeepAnchor])
def test_ticker_appends_after_cursor_move_or_selection(qt_application, mode):
    ticker = TranslationTicker()
    assert ticker.add_gloss("HELLO")
    ticker.text_display.moveCursor(QTextCursor.Start, mode)
    assert ticker.text_display.textCursor().hasSelection() == (mode == QTextCursor.KeepAnchor)

    assert ticker.add_gloss("YES")
    assert ticker.text == "HELLO YES"
    assert ticker.text_display.textCursor().atEnd()


def test_continuous_gloss_needs_a_boundary_even_after_long_gaps(qt_application):
    now = 0.0
    ticker = TranslationTicker(clock=lambda: now)
    ticker.observe_gesture(idle=False, recording=True)
    assert ticker.add_gloss("HELLO")
    for now in (0.5, 1.0, 1.5, 2.0, 3.0, 12.0):
        ticker.observe_gesture(idle=False, recording=True)
        assert not ticker.add_gloss("HELLO")
    assert ticker.text == "HELLO"
    assert ticker.add_gloss("WORLD")
    assert ticker.text == "HELLO WORLD"
    assert ticker.text_display.textCursor().atEnd()


def test_identical_sign_after_new_recording_or_observed_silence(qt_application):
    now = 0.0
    ticker = TranslationTicker(clock=lambda: now)
    assert ticker.add_gloss("HELLO")
    ticker.observe_gesture(idle=True, recording=False)
    ticker.observe_gesture(idle=False, recording=True)
    assert ticker.add_gloss("HELLO")
    ticker.observe_gesture(idle=True, recording=False)
    now = 2.0
    # One old idle sample plus elapsed time does not establish silence.
    assert not ticker.add_gloss("HELLO")
    ticker.observe_gesture(idle=True, recording=False)
    now = 3.5
    ticker.observe_gesture(idle=True, recording=False)
    assert ticker.add_gloss("HELLO")
    assert ticker.text == "HELLO HELLO HELLO"


def test_translation_ticker_clear_resets_text(qt_application) -> None:
    ticker = TranslationTicker()
    ticker.add_gloss("HELLO")
    ticker.add_gloss("WORLD")

    ticker.clear()

    assert ticker.text == ""
    assert ticker.glosses == ()
    assert ticker.add_gloss("WORLD")
    assert ticker.text == "WORLD"


def test_settings_threshold_slider_updates_configuration(qt_application) -> None:
    settings = RuntimeSettings(confidence_threshold=0.65)
    dialog = SettingsDialog(settings)

    dialog.confidence_slider.setValue(78)
    qt_application.processEvents()

    assert settings.confidence_threshold == pytest.approx(0.78)
    assert dialog.confidence_value.text() == "0.78"

    dialog.stereo_checkbox.setChecked(True)
    assert settings.stereo_enabled is True


def test_frame_mailbox_coalesces_pending_updates(qt_application) -> None:
    worker = PipelineWorker(RuntimeSettings())
    delivered = []
    worker.frames_ready.connect(lambda front, side: delivered.append((front, side)))
    first = np.zeros((2, 2, 3), dtype=np.uint8)
    latest = np.ones((2, 2, 3), dtype=np.uint8)

    worker._publish_frames(first, first)
    worker._publish_frames(latest, latest)
    qt_application.processEvents()

    assert len(delivered) == 1
    consumed = worker.consume_latest_frames()
    assert consumed is not None
    np.testing.assert_array_equal(consumed[0], latest)


def test_single_camera_telemetry_is_explicit() -> None:
    display = map_telemetry(
        {
            "single_camera": True,
            "fusion_status": "[SINGLE-CAMERA FALLBACK]",
            "fps": 20.0,
        }
    )

    assert display.sync_text == "[SINGLE-CAMERA FALLBACK]"
    assert display.fusion_text == "[SINGLE-CAMERA FALLBACK]"


def test_video_widget_keeps_bgr_frame_without_copy(qt_application) -> None:
    widget = VideoWidget("Front")
    frame = np.zeros((8, 12, 3), dtype=np.uint8)
    frame[0, 0] = (7, 11, 19)

    widget.set_frame(frame)
    widget.show()
    qt_application.processEvents()

    assert widget._frame is frame
    assert widget._image is not None
    assert widget._image.format() == widget._image.Format_BGR888
    assert widget._image.width() == 12
    assert widget._image.height() == 8
    assert int(widget._image.constBits()) == frame.ctypes.data
