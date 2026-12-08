
from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtWidgets import (
    QWidget,
    QFrame,
    QLabel,
    QHBoxLayout,
    QVBoxLayout,
    QSizePolicy,
)

from ui.events import SubtitleEvent


LANGUAGE_NAMES = {
    "en": "English",
    "it": "Italian",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "ja": "Japanese",
    "hi": "Hindi",
}


def format_subtitle(text, max_chars=None):
    """Normalise whitespace, preserving the full phrase unless a limit is requested."""

    text = " ".join(text.split())

    if max_chars is None or len(text) <= max_chars:
        return text

    return text[:max_chars].rstrip() + "…"

class SubtitleOverlay(QWidget):
    """Transparent, click-through subtitle window."""

    def __init__(
        self,
        screen,
        mode="bilingual",
        bottom_margin=100,
        preview_hold_ms=2500,
        final_hold_ms=4000,
    ):
        super().__init__()

        if mode not in {"bilingual", "translated"}:
            raise ValueError(
                "Mode must be bilingual or translated."
            )

        self.mode = mode
        self.preview_hold_ms = preview_hold_ms
        self.final_hold_ms = final_hold_ms

        self.latest_id = -1
        self.latest_stage = None

        # Native, transparent overlay window.
        flags = (
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )

        self.setWindowFlags(flags)

        self.setAttribute(
            Qt.WidgetAttribute.WA_TranslucentBackground,
            True,
        )

        self.setAttribute(
            Qt.WidgetAttribute.WA_ShowWithoutActivating,
            True,
        )

        self.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents,
            True,
        )

        self.setFocusPolicy(
            Qt.FocusPolicy.NoFocus
        )

        self.setWindowTitle("LiveCaption Overlay")
        self.setGeometry(screen.geometry())

        self._build_interface(
            screen.geometry().width(),
            bottom_margin,
        )

        # Automatically clear outdated subtitles.
        self.clear_timer = QTimer(self)
        self.clear_timer.setSingleShot(True)
        self.clear_timer.timeout.connect(
            self.clear_subtitles
        )

    def _build_interface(self, screen_width, margin):
        root = QVBoxLayout(self)

        root.setContentsMargins(
            25, 25, 25, margin
        )

        root.addStretch(1)

        horizontal = QHBoxLayout()
        horizontal.addStretch(1)

        self.panel = QFrame(self)
        self.panel.setObjectName("subtitlePanel")

        panel_width = max(
            280,
            min(1100, int(screen_width * 0.78)),
        )

        self.panel.setFixedWidth(panel_width)

        self.panel.setStyleSheet("""
            QFrame#subtitlePanel {
                background-color: rgba(7, 12, 23, 210);
                border-radius: 14px;
            }
        """)

        content = QVBoxLayout(self.panel)

        content.setContentsMargins(
            24, 14, 24, 18
        )
        content.setSpacing(7)

        self.status_label = QLabel()
        self.status_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        self.status_label.setStyleSheet("""
            color: #9CAFC4;
            font-family: "Segoe UI";
            font-size: 12px;
            font-weight: 600;
            background: transparent;
        """)

        self.original_label = QLabel()
        self.original_label.setTextFormat(
            Qt.TextFormat.PlainText
        )
        self.original_label.setWordWrap(True)
        self.original_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        self.original_label.setStyleSheet("""
            color: #CBD5E1;
            font-family: "Segoe UI";
            font-size: 19px;
            background: transparent;
        """)

        self.translation_label = QLabel()
        self.translation_label.setTextFormat(
            Qt.TextFormat.PlainText
        )
        self.translation_label.setWordWrap(True)
        self.translation_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.translation_label.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Minimum,
        )

        content.addWidget(self.status_label)
        content.addWidget(self.original_label)
        content.addWidget(self.translation_label)

        horizontal.addWidget(self.panel)
        horizontal.addStretch(1)

        root.addLayout(horizontal)

        # Initially nothing is displayed.
        self.panel.hide()

    @Slot(object)
    def on_subtitle(self, event: SubtitleEvent):
        """Render a translation event on the GUI thread."""

        # Ignore older results arriving late.
        if event.utterance_id < self.latest_id:
            return

        # A final result must never be overwritten
        # by a provisional result for the same phrase.
        if event.utterance_id == self.latest_id:
            if self.latest_stage == "final":
                return

        self.latest_id = event.utterance_id
        self.latest_stage = event.stage

        source = (
            event.source_language or "unknown"
        )

        source_name = LANGUAGE_NAMES.get(
            source, source.upper()
        )

        target_name = LANGUAGE_NAMES.get(
            event.target_language,
            event.target_language.upper(),
        )

        is_preview = event.stage == "preview"

        if event.error or not event.translated:
            status = ("SOURCE ONLY · TRANSLATION UNAVAILABLE" if event.error
                      else "SOURCE ONLY")
            if is_preview:
                status += "  ·  LIVE"

            # Explicitly show source text rather
            # than mislabelling it as translated.
            text = event.original
            show_original = False

        else:
            status = (
                f"{source_name} → {target_name}"
            )

            if is_preview:
                status += "  ·  LIVE"

            text = (
                event.translated or event.original
            )

            show_original = (
                self.mode == "bilingual"
                and bool(event.original.strip())
            )

        self.status_label.setText(status)

        self.original_label.setText(
            format_subtitle(event.original)
        )
        self.original_label.setVisible(
            show_original
        )

        self.translation_label.setText(
            format_subtitle(text)
        )

        if is_preview:
            foreground = "#D5E1ED"
        else:
            foreground = "#FFFFFF"

        self.translation_label.setStyleSheet(f"""
            color: {foreground};
            font-family: "Segoe UI";
            font-size: 22px;
            font-weight: 600;
            background: transparent;
        """)

        self.panel.show()

        duration = (
            self.preview_hold_ms
            if is_preview
            else self.final_hold_ms
        )

        self.clear_timer.start(duration)

    @Slot()
    def clear_subtitles(self):
        self.panel.hide()
