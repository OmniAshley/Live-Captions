
import sys

from translation.argos_engine import ArgosEngine
import argostranslate.package as package


DEFAULT_PAIRS = [
    "it_en",
    "fr_en",
    "es_en",
    "de_en",
    "ja_en",
    "hi_en",
]

SAMPLES = {
    "it": "Ciao, come stai oggi?",
    "fr": "Bonjour, comment allez-vous ?",
    "es": "Hola, ¿cómo estás hoy?",
    "de": "Hallo, wie geht es dir heute?",
    "ja": "こんにちは。お元気ですか？",
    "hi": "नमस्ते, आज आप कैसे हैं?",
    "en": "Hello, how are you today?",
}


def main():
    requested = sys.argv[1:] or DEFAULT_PAIRS
    pairs = []

    for name in requested:
        parts = name.lower().split("_")

        if len(parts) != 2:
            raise ValueError(
                f"Invalid language pair: {name}"
            )

        pairs.append(tuple(parts))

    print("Updating Argos model index...")
    package.update_package_index()

    available = {
        (p.from_code, p.to_code): p
        for p in package.get_available_packages()
        if p.type == "translate"
    }

    installed = {
        (p.from_code, p.to_code)
        for p in package.get_installed_packages()
        if p.type == "translate"
    }

    for source, target in pairs:
        key = (source, target)

        if key in installed:
            print(f"[EXISTS] {source} -> {target}")
            continue

        model = available.get(key)

        if model is None:
            print(
                f"[UNAVAILABLE] {source} -> {target}"
            )
            continue

        print(f"[INSTALL] {source} -> {target}")

        archive = model.download()
        package.install_from_path(archive)

        print(f"[READY] {source} -> {target}")

    print("\nWarming up translation models...")

    engine = ArgosEngine()

    for source, target in pairs:
        sample = SAMPLES.get(
            source, "Hello world."
        )

        try:
            result = engine.translate(
                sample, source, target
            )
            print(
                f"[TEST {source}->{target}] {result}"
            )
        except Exception as exc:
            print(
                f"[WARNING {source}->{target}] {exc}"
            )

    print("\nModel setup finished.")


if __name__ == "__main__":
    main()