"""Convert Hungarian text to Chotu v0.3 phoneme IDs.

Hungarian support is text-to-phoneme only for now. The released v0.3 model
and voices are English-trained, so Hungarian speech is not intelligible yet.
This example shows the Hungarian phonemization path (lang="hu").

Run: python examples/hungarian.py
"""

from chotu_tts import get_vocab_path
from chotu_tts.cli.textnorm import text_to_phoneme_ids

TEXT = "Helló világ! Ez egy magyar mondat."


def main() -> None:
    ids = text_to_phoneme_ids(TEXT, get_vocab_path(), "af_heart", lang="hu")
    print(f"text: {TEXT}")
    print(f"phonemes: {len(ids) - 2}")
    print(f"ids: {ids}")


if __name__ == "__main__":
    main()
