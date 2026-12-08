"""Explicit Argos model installation and smoke tests; never runs at app startup."""
import argparse
import os
import sys

from config import load_settings

SAMPLES = {
    "hi": "नमस्ते, आप कैसे हैं?",
    "en": "Hello, how are you today?",
    "it": "Ciao, come stai oggi?",
    "fr": "Bonjour, comment allez-vous ?",
    "es": "Hola, ¿cómo estás hoy?",
    "de": "Hallo, wie geht es dir heute?",
    "ja": "こんにちは。お元気ですか？",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", nargs="*", help="Model pairs such as hi_en (default: hi_en)")
    parser.add_argument("--list", action="store_true", help="List installed packages without downloading")
    parser.add_argument("--config", help="Use the same JSON settings as main.py")
    args = parser.parse_args(argv)
    from asr.languages import normalise_language
    pairs = []
    for value in args.pairs or ["hi_en"]:
        parts = value.lower().split("_")
        if len(parts) != 2 or not all(normalise_language(code) for code in parts):
            parser.error(f"Invalid language pair: {value}")
        pairs.append(tuple(normalise_language(code) for code in parts))
    from pathlib import Path
    local = Path(__file__).with_name("config.local.json")
    config = args.config or os.getenv("LIVECAPTION_CONFIG") or (local if local.exists() else None)
    settings = load_settings(config)
    from translation.argos_engine import ArgosEngine, configure_argos
    configure_argos(settings.translation)
    import argostranslate.package as package
    installed = {(p.from_code, p.to_code) for p in package.get_installed_packages() if p.type == "translate"}
    if args.list:
        for source, target in sorted(installed):
            print(f"{source} -> {target}")
        return 0
    missing = [(s, t) for s, t in pairs if s != t and (s, t) not in installed]
    failures = 0
    if missing:
        print("Updating Argos package index...")
        package.update_package_index()
        available = {(p.from_code, p.to_code): p for p in package.get_available_packages()
                     if p.type == "translate"}
        for pair in missing:
            model = available.get(pair)
            if model is None:
                print(f"UNAVAILABLE: {pair[0]} -> {pair[1]}")
                failures += 1
                continue
            print(f"Installing {pair[0]} -> {pair[1]}")
            package.install_from_path(model.download())
    engine = ArgosEngine(settings.translation)
    for source, target in pairs:
        try:
            print(f"Route {source}->{target}: {engine.check_route(source, target)}")
            sample = SAMPLES.get(source)
            if sample:
                print(f"Sample: {sample}\nResult: {engine.translate(sample, source, target)}")
            else:
                print("No built-in sample; use main.py --translate-text with a source-language sentence.")
        except Exception as exc:
            print(f"FAILED {source}->{target}: {exc}")
            failures += 1
    return int(failures > 0)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"Model setup failed: {exc}", file=sys.stderr)
        sys.exit(1)
