# Hungarian support: status and follow-up ideas

Hungarian support is **text-to-phoneme only** for now. Hungarian text-to-phoneme works in Python and JS through `--lang hu` / `lang: "hu"`.
The released v0.3 model and voices are English-trained, so `--lang hu` speech is not intelligible Hungarian.
Two fine-tune attempts on Hungarian data collapsed (see "Hungarian model and voice" below), so no Hungarian model or voice ships.
This file lists what is done, what is started, and what is open. Open items are ranked by value.

## Done

1. **Hungarian text-to-phoneme (G2P).**
   `--lang` (CLI) and `lang` (Python API, JS API) select the phonemization language. The default is `en`, which follows the voice accent. `hu` uses uccharan's Hungarian word table. `README.md` and `js/README.md` document this, and `examples/hungarian.py` shows it.

2. **Test against the pinned `uccharan` version.**
   `scripts/check_pinned_uccharan.sh` runs the Hungarian tests in a temporary venv with the locked Python version and with the npm version. It also checks that the committed JS test vocab (`js/test/fixtures/vocab.json`) still holds every Hungarian IPA symbol, because that file is a separate copy.

3. **Clear error for a missing Hungarian word table.**
   Python and JS now name the language, give the pack file and its path, and say how to fix it. Python suggests `python -m uccharan.packs hu`. JS suggests copying `data/hu.ucd` from the npm package and calling `uccharan.init({ dataBaseUrl })`. Both READMEs have an offline section.

4. **Supported-languages docs.**
   The README has a contents entry and a section that lists `en` and `hu`. It says that the v0.3 model and voices are English-trained. `examples/README.md` lists `hungarian.py`.

5. **Hungarian smoke test.**
   `tests/integration/test_onnx_integration.py` has `test_onnx_hungarian_not_silent`, marked `integration`. It synthesizes `Helló világ!` with the ONNX backend and checks that the WAV is mono 24 kHz and not silent.

6. **Data and training pipeline accept Hungarian.**
   `data/prepare_css10_hu.py` turns the CSS10 Hungarian dataset (`KTH/hungarian-single-speaker-tts`, CC0, about 10 h, one speaker) into 24 kHz WAVs, Hungarian phoneme ids, and approximate durations. `data/extract_features.py` and `data/build_manifest.py` take `lang` and `spk_id` from each row. `training/train_vocoder.py` and `training/export_onnx.py` load the released `predictor_state_dict` key. `data/README.md` has a Hungarian fine-tune section.

7. **Fine-tune helper.**
   `scripts/finetune_hungarian.sh` downloads one parquet shard, prepares data, extracts features, and runs stage-3 fine-tuning from the released v0.3 checkpoint. Every step is env-overridable (`LIMIT`, `STEPS`, `RESUME`, and others).

8. **Quality check script.**
   `scripts/eval_hungarian.py` synthesizes 10 fixed Hungarian sentences and transcribes them with faster-whisper. It reports micro WER, CER, and audio length. `--onnx-path` and `--voice-path` compare local checkpoints.

## Started, not finished

1. **Hungarian model and voice (blocked; not shipped).**
   Both fine-tune attempts collapsed. Scores from `scripts/eval_hungarian.py` on the 10 test sentences:

   | Model | WER | CER | Audio |
   | --- | --- | --- | --- |
   | Released v0.3 (English) | 106.2% | 43.5% | 35.66 s |
   | GAN fine-tune, 200 clips, 3,000 steps | 120.3% | 90.1% | — |
   | Supervised predictor fine-tune, 645 clips, 5,000 steps | 103.1% | 83.9% | — |

   The released English model is still the best result, and it is not intelligible Hungarian. The fine-tuned models are worse. The local artifacts (`outputs/export/hu_3k/`, `outputs/export/hu_pred/`) are not shipped and should not be released.
   Decision: keep Hungarian as text-to-phoneme only until a usable model exists.
   If this work restarts, try:
   - Use the full CSS10 Hungarian dataset (all 7 shards, about 10 h).
   - Improve duration alignment; the current durations come from faster-whisper word timestamps and are rough.
   - Try a different base model or train from scratch on Hungarian, rather than adapting the tiny English v0.3 model.
   - Check the ONNX int8 export and the ASR score after each run.

2. **Human listening score.**
   The script gives a numeric score only. Nobody has listened to the Hungarian output yet. Add a short 1–5 score for accent and clarity to each run.

3. **Which Hungarian phonemes did the model learn?**
   Every Hungarian symbol is in `vocab.json` and covered by tests, but the model saw mostly English training text. Sounds like `ø`, `ɟ`, `ɲ`, `ʧ`, `ʤ`, and the long vowels need a listen check and a count of symbol use in the Hungarian training transcripts. Also test whether secondary stress marks (`ˌ`) help.

4. **Publish a Hungarian model and voice.**
   Not possible with the current checkpoints; the fine-tuned files collapsed and must not be shipped. When a usable Hungarian model exists, add Hungarian voices to `config.py` and `index.js`, and upload the model and voice to a Hugging Face repo. Keep the English v0.3 repo unchanged.

## Not started

1. **Pronunciation override list for names and loanwords.**
   Reason: uccharan's word table has about 2.4k words and still fails on many names and foreign words. A shared word-to-IPA file, used by Python and JS, fixes these without retraining. The JS API already has `synthesizePhonemes`; a text-level override makes it usable from text.

2. **Split long text at punctuation, not only at 4 words.**
   Reason: streaming splits after 4 words and ignores commas and sentence ends. Hungarian words are long, so chunk length varies. Splitting at clause boundaries can improve both the first-chunk delay and the prosody.

3. **Automatic language detection or voice-name language defaults.**
   Reason: this is convenient, but an explicit `lang` option was chosen on purpose. A wrong guess makes bad audio without a warning. Keep this last unless users ask for it.
