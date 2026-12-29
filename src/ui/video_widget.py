"""Coalesced, copy-free BGR frame painting on the Qt UI thread."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
from PyQt5.QtCore import QRectF, Qt, pyqtSlot
from PyQt5.QtGui import QColor, QImage, QPainter
from PyQt5.QtWidgets import QLabel, QWidget


from .theme import icon


class VideoWidget(QLabel):
    """Keep the NumPy frame alive while QImage wraps its memory for painting."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.title = title
        self._camera_icon = icon("camera", "#78929f")
        self._frame: np.ndarray | None = None
        self._image: QImage | None = None
        self._expires_at_ns: int | None = None
        self._clock_ns = time.monotonic_ns
        self.setObjectName("videoViewport")
        self.setAccessibleName(title)
        self.placeholder = title
        self._letterbox_color = QColor("#080808")
        self.setMinimumSize(220, 94)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)

    @property
    def has_frame(self) -> bool:
        return self._image is not None

    def set_fallback_background(self, enabled: bool) -> None:
        """Blend the unused fitted-preview area into the surrounding panel."""
        color = QColor("#19232a" if enabled else "#080808")
        if color != self._letterbox_color:
            self._letterbox_color = color
            self.update()

    def reset_preview(self, placeholder: str) -> None:
        self._image = None
        self._frame = None
        self._expires_at_ns = None
        self._clock_ns = time.monotonic_ns
        self.placeholder = placeholder
        self.update()

    @pyqtSlot(np.ndarray)
    def set_frame(
        self, frame: np.ndarray, *, expires_at_ns: int | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
            return
        if frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
            return
        # The capture/display workers produce C-contiguous BGR. Only unusual
        # sliced arrays need a copy; never convert BGR to RGB or to a pixmap.
        if not frame.flags.c_contiguous:
            frame = np.ascontiguousarray(frame)
        height, width = frame.shape[:2]
        self._frame = frame
        self._expires_at_ns = expires_at_ns
        self._clock_ns = clock_ns
        self._image = QImage(
            frame.data, width, height, frame.strides[0], QImage.Format_BGR888
        )
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), self._letterbox_color)
        image = self._image
        expired = self._expires_at_ns is not None and self._clock_ns() >= self._expires_at_ns
        if expired:
            image = None
        if image is None:
            painter.setPen(QColor("#b2bfd1"))
            center = self.rect().center()
            self._camera_icon.paint(painter, center.x() - 18, center.y() - 32, 36, 36)
            painter.drawText(
                self.rect().translated(0, 22), Qt.AlignCenter,
                "No live camera signal" if expired else self.placeholder,
            )
            return
        scale = min(self.width() / image.width(), self.height() / image.height())
        target_width = image.width() * scale
        target_height = image.height() * scale
        destination = QRectF(
            (self.width() - target_width) / 2,
            (self.height() - target_height) / 2,
            target_width,
            target_height,
        )
        painter.drawImage(destination, image)


__all__ = ["VideoWidget"]
