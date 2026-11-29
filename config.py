
import os

# "auto" uses Whisper's language identification.
# Alternatively: "it", "fr", "ja", "es", etc.
SOURCE_LANGUAGE = os.getenv(
    "LIVECAPTION_SOURCE", "auto"
).lower()

# Language of the translated subtitles.
TARGET_LANGUAGE = os.getenv(
    "LIVECAPTION_TARGET", "en"
).lower()

# Translate interim results as well as final ones.
# Disable if translation increases the backlog.
TRANSLATE_PREVIEWS = True

# Local Whisper inference endpoint.
WHISPER_URL = "http://127.0.0.1:8080/inference"

# ======================================
# V0.4 - Subtitle overlay configuration
# ======================================

# "bilingual" or "translated"
OVERLAY_MODE = "bilingual"

# 0 = primary monitor in most configurations.
# Additional monitors use 1, 2, etc.
OVERLAY_SCREEN = 0

# Distance from bottom of screen in Qt pixels.
OVERLAY_BOTTOM_MARGIN = 100

# How long provisional subtitles remain visible.
OVERLAY_PREVIEW_HOLD_MS = 2500

# How long final subtitles remain visible.
OVERLAY_FINAL_HOLD_MS = 4000
