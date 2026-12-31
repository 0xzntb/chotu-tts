# Hungarian support: status and follow-up ideas

Hungarian support is **text-to-phoneme only** for now. Hungarian text-to-phoneme works in Python and JS through `--lang hu` / `lang: "hu"`.
The released v0.3 model and voices are English-trained, so `--lang hu` speech is not intelligible Hungarian.
Several fine-tune attempts on Hungarian data (up to 6.3 h, wav2vec2 forced alignment, supervised and end-to-end) did not reach usable quality (see "Hungarian model and voice" below), so no Hungarian model or voice ships.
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
   `data/prepare_css10_hu.py` turns the CSS10 Hungarian dataset (`KTH/hungarian-single-speaker-tts`, CC0, about 10 h, one speaker) into 24 kHz WAVs, Hungarian phoneme ids, and forced-aligned phoneme durations. Alignment uses the Hungarian wav2vec2 CTC ONNX model (`XDcobra/wav2vec2-large-xlsr-53-hungarian-ONNX`): character spans from CTC Viterbi are mapped to uccharan IPA tokens with Hungarian digraph/long-vowel rules. A global frame-shift check confirmed the labels peak at 0 ms offset (near-centroid accuracy 18.9% at 0 vs 14% at ±125 ms), and the BOS position matches leading silence within 2 ms. `data/extract_features.py` and `data/build_manifest.py` take `lang` and `spk_id` from each row. `training/train.py` has duration-total, mcep-delta, and log-mel spectral-envelope losses (`--dur-loss`, `--dur-total-weight`, `--mcep-delta-weight`, `--env-weight`, `--env-delta-weight`, `--latent-weight`). `training/train_vocoder.py` accepts `--init-predictor`, `--init-ckpt`, `--resume`, `--pred-dur-total-weight`, `--pred-mcep-weight`, `--pred-mcep-delta-weight`, `--pred-env-weight`, and `--pred-env-delta-weight`. `training/export_onnx.py` loads the released `predictor_state_dict` key. `data/README.md` has a Hungarian fine-tune section.

7. **Fine-tune helper.**
   `scripts/finetune_hungarian.sh` downloads one parquet shard and the wav2vec2 aligner, prepares data with `data/prepare_css10_hu.py`, extracts features, and runs stage-3 end-to-end fine-tuning from the released v0.3 checkpoint. Every step is env-overridable (`PARQUETS`, `LIMIT`, `STEPS`, `RESUME`, and others).

8. **Quality check script.**
   `scripts/eval_hungarian.py` synthesizes 10 fixed Hungarian sentences and transcribes them with faster-whisper. It reports micro WER, CER, and audio length. `--onnx-path` and `--voice-path` compare local checkpoints.

## Started, not finished

1. **Hungarian model and voice (blocked; not shipped).**
   All fine-tune attempts are worse than, or not clearly better than, the released English model. Scores from `scripts/eval_hungarian.py` on the 10 test sentences:

   | Model | WER | CER | Audio |
   | --- | --- | --- | --- |
   | Released v0.3 (English) | 106.2% | 43.5% | 35.66 s |
   | GAN fine-tune, 200 clips, 3,000 steps | 120.3% | 90.1% | — |
   | Supervised predictor fine-tune, 645 clips, 5,000 steps | 103.1% | 83.9% | — |
   | wav2vec2 alignment + E2E, 681 clips, 1,500 steps | 104.7% | 57.8% | 30.34 s |

   Later runs were checked quickly on the first 3 fixed sentences (or on CSS10 held-out clips):
   - wav2vec2 alignment, 1,658 clips, E2E 4,000 steps: first-3 CER about 52–54%; audio length close to reference.
   - 2,977 clips, E2E resumed to 6,000 total steps: CSS10 clip CER fell to 31.2%, but first-3 test-sentence CER rose to 71.8% (domain overfit); stopped.
   - mcep temporal sharpening and blending with the released predictor did not improve the 3-sentence score.

   Diagnostics show the bottleneck is the predictor's spectral envelope, not alignment or the vocoder:
   - Oracle CSS10 features through the released vocoder give CER 1.6–12.3% on held-out clips.
   - Replacing only the predicted mcep with ground-truth mcep raises the supervised model from CER 73.4% to 3.1%; replacing f0/voicing/bap/energy does not help.
   - Predicted mcep motion is still too flat: frame-difference magnitude about 0.015–0.016 vs 0.062 ground truth (the released model has 0.038 but worse static formants).
   - Supervised stage-2 fine-tuning over-smooths; end-to-end mel/GAN training sharpens partly, but on CPU it sees only about 0.25–1 epoch of data in the runs above. Total duration calibration is fixed by `--dur-total-weight 3` (duration ratio ~1.0).
   - Longer narrow single-speaker CSS10 training improves in-domain clips but hurts the general test sentences.

   Decision: keep Hungarian as text-to-phoneme only until a usable model exists. Local artifacts under `outputs/` (old exports, `outputs/export/hu_w2v_e2e/`, checkpoints in `outputs/runs/`) are not shipped and must not be released.
   The current manifest has 2,977 aligned clips (6.3 h); 1,538 of the 4,515 staged CSS10 clips remain unaligned (resume `data/prepare_css10_hu.py ... --resume`; about 1.13 s/clip wall with 4 workers).
   If this work restarts, prioritize:
   - Use more CPU/GPU time or a larger/multilingual base model trained on Hungarian; the tiny English v0.3 predictor needs many more epochs than CPU runs allowed, and narrow CSS10 fine-tuning forgets English generalization.
   - Fix spectral-envelope dynamics directly (e.g., train on GPU with mel/spectral losses or use a teacher such as a pretrained Hungarian TTS model for distillation) instead of more supervised mcep L1.
   - If continuing CSS10, finish the remaining 1,538 alignments, extract their features, and use a held-out split of both CSS10 and the 10 fixed sentences to watch for domain overfit.
   - Keep checking the ONNX int8 export and `scripts/eval_hungarian.py` after each run.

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
