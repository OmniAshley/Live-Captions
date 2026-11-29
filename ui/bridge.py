
from PySide6.QtCore import QObject, Signal


class SubtitleBridge(QObject):
    """Pass subtitle events to the GUI thread."""

    subtitle_ready = Signal(object)