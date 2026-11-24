
import os

# Set these before importing Argos.
os.environ["ARGOS_MODEL_PROVIDER"] = "OPENNMT"
os.environ["ARGOS_CHUNK_TYPE"] = "MINISBD"
os.environ["ARGOS_DEVICE_TYPE"] = "cpu"

import argostranslate.translate as argos


class TranslationUnavailableError(RuntimeError):
    pass


class ArgosEngine:
    """Offline translation backend for LiveCaption."""

    def __init__(self):
        self.routes = {}

    def _get_route(self, source: str, target: str):
        key = (source, target)

        if key in self.routes:
            return self.routes[key]

        source_language = (
            argos.get_language_from_code(source)
        )
        target_language = (
            argos.get_language_from_code(target)
        )

        if (
            source_language is None
            or target_language is None
        ):
            raise TranslationUnavailableError(
                f"Language not installed: "
                f"{source} -> {target}"
            )

        route = source_language.get_translation(
            target_language
        )

        if route is None:
            raise TranslationUnavailableError(
                f"No translation route installed: "
                f"{source} -> {target}"
            )

        self.routes[key] = route
        return route

    def translate(
        self,
        text: str,
        source: str,
        target: str,
    ) -> str:
        if not text.strip():
            return ""

        source = source.lower()
        target = target.lower()

        # Do not translate text already in the target
        # language.
        if source == target:
            return text

        route = self._get_route(source, target)

        return route.translate(text).strip()