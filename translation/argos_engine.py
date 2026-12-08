"""Lazy offline translation backend with explicit model-route validation."""
import logging
import os

from config import TranslationConfig

log = logging.getLogger(__name__)


class TranslationUnavailableError(RuntimeError):
    pass


def configure_argos(config):
    os.environ.setdefault("ARGOS_MODEL_PROVIDER", "OPENNMT")
    os.environ.setdefault("ARGOS_CHUNK_TYPE", config.chunk_type)
    os.environ.setdefault("ARGOS_DEVICE_TYPE", config.device)
    if os.environ["ARGOS_MODEL_PROVIDER"] != "OPENNMT":
        raise TranslationUnavailableError("This backend requires ARGOS_MODEL_PROVIDER=OPENNMT")


class ArgosEngine:
    def __init__(self, config=None, *, backend=None, installed_pairs=None):
        self.config = config or TranslationConfig()
        self.backend = backend
        self.installed_pairs = installed_pairs
        self.routes = {}

    def _load_backend(self):
        if self.backend is None:
            # Respect explicit Argos environment settings instead of overwriting them.
            configure_argos(self.config)
            self.installed_routes()
            import argostranslate.translate as argos
            logging.getLogger("argostranslate.utils").setLevel(
                logging.DEBUG if logging.getLogger().isEnabledFor(logging.DEBUG) else logging.WARNING)
            self.backend = argos
            log.info("Argos device=%s chunk_type=%s installed_pairs=%s",
                     os.environ["ARGOS_DEVICE_TYPE"], os.environ["ARGOS_CHUNK_TYPE"],
                     sorted(self.installed_pairs))
        return self.backend

    def installed_routes(self):
        if self.installed_pairs is None:
            configure_argos(self.config)
            import argostranslate.package as package
            self.installed_pairs = {(p.from_code, p.to_code) for p in package.get_installed_packages()
                                    if p.type == "translate"}
        return sorted(self.installed_pairs or ())

    def route_status(self, source, target):
        """Check installed metadata without loading sentence splitters/model weights."""
        if source == target:
            return "identity"
        pairs = self.installed_routes()
        if (source, target) in pairs:
            return "direct"
        if self.config.allow_pivot:
            seen, pending = {source}, [source]
            while pending:
                current = pending.pop()
                for start, end in pairs:
                    if start == current and end not in seen:
                        if end == target:
                            return "pivot"
                        seen.add(end)
                        pending.append(end)
        raise TranslationUnavailableError(
            f"No permitted model route for {source}->{target}. Run: python setup_models.py {source}_{target}")

    def check_route(self, source, target):
        if source == target:
            return "identity"
        self._get_route(source, target)
        return "direct" if (source, target) in (self.installed_pairs or ()) else "pivot"

    def _get_route(self, source, target):
        key = (source, target)
        if key in self.routes:
            return self.routes[key]
        argos = self._load_backend()
        if not self.config.allow_pivot and key not in (self.installed_pairs or ()):
            raise TranslationUnavailableError(
                f"No direct model for {source}->{target}. Run: python setup_models.py {source}_{target}")
        src = argos.get_language_from_code(source)
        dst = argos.get_language_from_code(target)
        route = src.get_translation(dst) if src is not None and dst is not None else None
        if route is None:
            raise TranslationUnavailableError(
                f"No installed route for {source}->{target}. Run: python setup_models.py {source}_{target}")
        self.routes[key] = route
        log.info("Translation route %s -> %s (%s)", source, target,
                 "direct" if key in (self.installed_pairs or ()) else "pivot")
        return route

    def translate(self, text, source, target):
        if not text.strip():
            return ""
        source, target = source.lower(), target.lower()
        if source == target:
            return text
        return self._get_route(source, target).translate(text).strip()
