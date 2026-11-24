
import os

# "auto" uses Whisper's language identification.
# Alternatively: "it", "fr", "ja", "es", etc.
SOURCE_LANGUAGE = os.getenv(
    "LIVECAPTION_SOURCE", "auto"
).lower()

# Language of the translated subtitles.
TARGET_LANGUAGE = os.getenv(
    "LIVECAPTION_TARGET", "it"
).lower()

# Translate interim results as well as final ones.
# Disable if translation increases the backlog.
TRANSLATE_PREVIEWS = True

# Local Whisper inference endpoint.
WHISPER_URL = "http://127.0.0.1:8080/inference"