# Hungarian support: follow-up ideas

Ranked by value. None of these are started yet.

1. **Ship Hungarian-trained voices and a Hungarian model.**
   Reason: This is the main quality gap. The current model is trained on English only, so Hungarian output has an English accent and weak Hungarian sounds. Train a small Hungarian model or fine-tune the predictor and vocoder on open Hungarian speech (for example Piper `hu_HU` voices or Common Voice Hungarian). Add new Hungarian voices to `config.py`, `index.js`, and the Hugging Face repo.

2. **Build a Hungarian quality check.**
   Reason: You cannot tell if any change helps without a score. Use a fixed set of Hungarian sentences. Run the output through a speech recognizer and compare the text back to the input. Add a small human listening score for accent and clarity. This is cheap and guides every later step.

3. **Check which Hungarian phonemes the model actually learned.**
   Reason: All Hungarian symbols exist in `vocab.json`, but the model only saw symbols used in English training text. Sounds like `ø`, `ɟ`, `ɲ`, `ʧ`, `ʤ`, and long vowels may be weak. Count symbol use in the training transcripts. For weak symbols, add Hungarian training data or map them to close English sounds. Also check whether secondary stress marks (`ˌ`) help, since Hungarian stress is mostly on the first syllable.

4. **Add Hungarian support to the data and training pipeline.**
   Reason: The repo's value is that others can train their own models. Let data prep, feature extraction, and training scripts accept Hungarian text and phonemes. Document a short Hungarian recipe. This lets the community train voices without touching code.

5. **Add a pronunciation override list for Hungarian names and loanwords.**
   Reason: `uccharan` uses a word table of about 2.4k words and still makes errors on names and foreign words. A simple file of word-to-IPA entries, shared by Python and JS, fixes those errors without retraining. The JS API already has `synthesizePhonemes`; this makes it usable from text.

6. **Test Hungarian against the pinned `uccharan` version in CI.**
   Reason: `pyproject.toml` and `uv.lock` use `uccharan` 1.2.2, but the test venv installed 1.4.2. Both gave the same Hungarian IPA, but a future package change could break the `hu` word table. Run the Hungarian tests on the locked versions in Python and npm. Also check that the JS test vocab copy still contains all Hungarian symbols, because it is a separate committed file.

7. **Handle the first-use Hungarian word-table download.**
   Reason: The first `lang="hu"` call downloads the Hungarian word table from the internet. Without network access, it fails with a package-level error. Add a clear message that names the language and the cache path. Optionally document how to pre-download the table or load it from a local path.

8. **Split long text at punctuation, not only at 4 words.**
   Reason: Streaming splits the text after 4 words, and does not look at commas or sentence ends. Hungarian words are often long, so chunk length varies a lot. Splitting at clause boundaries can improve both the first-chunk delay and the prosody.

9. **Add a Hungarian smoke test to CI.**
   Reason: The current Hungarian synthesis run is manual (`examples/hungarian.py`). A marked integration test that synthesizes one short Hungarian sentence and checks that the WAV is not silent would catch model, vocab, or download breaks.

10. **Add a supported-languages section and more Hungarian examples.**
    Reason: Discoverability is low now. Users only learn about `hu` from the CLI help and a small README note. A short table of supported languages, with the English-only voice caveat, sets the right expectation.

11. **Add automatic language detection or voice-name language defaults.**
    Reason: This is convenient, but an explicit `lang` option was chosen on purpose. A wrong guess makes bad audio silently. Keep this last unless users ask for it.
