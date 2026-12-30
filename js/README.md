# chotu-tts (JS/Wasm)

Ultra-small streaming text-to-speech in the browser and Node: the `.ctts`
C++20 engine compiled to WebAssembly, uccharan G2P, model/voices fetched
from Hugging Face on first use (then cached). 24 kHz mono `Float32Array`.

```sh
npm i chotu-tts
```

```js
import { ChotuTTS } from "chotu-tts";

const tts = await ChotuTTS.create({ voice: "af_heart" }); // bf_*/bm_* = British G2P
const pcm = await tts.synthesize("Hello from Chotu TTS!"); // Float32Array @ 24 kHz

for await (const chunk of tts.stream("Streaming, chunk by chunk.")) {
  // play chunk (e.g. AudioContext) as it arrives
}
```

Custom pronunciations live in **your app**: convert a word to IPA at
inference time, then pass the phonemes straight to the model.

```js
tts.synthesizePhonemes("pətˈɑn");      // IPA -> model
tts.synthesizeIds([0, 12, 30, 0]);     // or raw Chotu phoneme ids
```

Options: `model: "int8" | "fp32"`, `modelBytes` / `voiceBytes` / `vocab`
overrides (offline use), `repoId` / `revision` for alternate HF repos,
`lang: "en" | "hu"` for the G2P language (`en` is the default and follows
the voice accent; `hu` is Hungarian text-to-phoneme only — the v0.3 model
and voices are English-trained, so Hungarian speech is not intelligible yet).
Voices: `af_bella` (default), `af_heart`, `af_nicole`, `am_adam`,
`am_fenrir`, `am_michael`, `bf_emma`, `bm_lewis`.

## Offline use (language packs)

`uccharan` ships its language packs as `data/<pack>.ucd` inside the npm
package (for example `data/hu.ucd` for Hungarian, `data/kokoro-en-us.ucd`
and `data/en-gb.ucd` for English). In Node these files are read from
`node_modules/uccharan/data/` automatically.

In the browser, `uccharan` fetches `data/<pack>.ucd` next to its module on
first use. To avoid that network fetch (offline, CSP, or self-hosting), copy
the pack files from `node_modules/uccharan/data/` into your public data
directory and point `uccharan` at it before the first phonemize call:

```js
import { init } from "uccharan";

init({ dataBaseUrl: "/uccharan-data/" }); // contains hu.ucd, kokoro-en-us.ucd, ...
```

If the pack is missing, `chotu-tts` throws an error that names the language,
the pack path, and how to serve it locally.

See `examples/node.mjs`. Python package: https://pypi.org/project/chotu-tts/
