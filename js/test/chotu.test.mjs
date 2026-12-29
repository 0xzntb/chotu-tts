import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import {
  ChotuTTS, ipaToPhonemeIds, isBritishVoice, LANGUAGES, loadVocab, phonemize, resolveLang, textToPhonemeIds,
} from "../src/index.js";

const root = join(dirname(fileURLToPath(import.meta.url)), "../..");
const wasmBuilt = existsSync(join(root, "js/wasm/chotu_tts.mjs")) && existsSync(join(root, "js/src/engine.js"));
// The .ctts model used below is a local training output (not in git), so skip
// end-to-end on fresh checkouts such as CI.
const modelPath = process.env.CHOTU_TEST_CTTS || join(root, "outputs/ctts/chotu_v0_3_int8.ctts");
const e2eReady = wasmBuilt && existsSync(modelPath) && existsSync(join(root, "outputs/ctts/voices/af_bella.bin"));

// Expected IPA strings are Python uccharan@1.2.2 (kokoro profile) outputs,
// verified byte-identical between the Python and npm builds.
const FIXTURES = [
  ["Hello world.", "af_bella", "həlˈO wˈɜɹld."],
  ["Hello world.", "bf_emma", "həlˈQ wˈɜːld."],
  ["schedule tomato", "af_bella", "skˈɛʤˌul təmˈATO"],
  ["schedule tomato", "bf_emma", "ʃˈɛdjuːl təmˈɑːtQ"],
];

test("isBritishVoice", () => {
  assert.equal(isBritishVoice("bf_emma"), true);
  assert.equal(isBritishVoice("bm_lewis"), true);
  assert.equal(isBritishVoice("af_bella"), false);
});

test("resolveLang", () => {
  assert.deepEqual([...LANGUAGES], ["en", "hu"]);
  assert.equal(resolveLang(undefined, "af_bella"), "en-us");
  assert.equal(resolveLang(null, "bf_emma"), "en-gb");
  assert.equal(resolveLang("en", "bf_emma"), "en-gb");
  assert.equal(resolveLang("en", "af_bella"), "en-us");
  assert.equal(resolveLang("en-gb", "af_bella"), "en-gb");
  assert.equal(resolveLang("hu", "af_bella"), "hu");
  assert.equal(resolveLang("hu", "bf_emma"), "hu");
  assert.throws(() => resolveLang("xx", "af_bella"), /Unsupported language/);
});

test("ipaToPhonemeIds adds BOS/EOS and skips unknown chars", () => {
  assert.deepEqual(ipaToPhonemeIds("ab?", { a: 3, b: 4 }), [0, 3, 4, 0]);
  assert.throws(() => ipaToPhonemeIds("???", {}), /No phonemes/);
});

test("textToPhonemeIds matches Python uccharan fixtures (US and GB)", async () => {
  // Hermetic: use the committed vocab fixture instead of fetching from
  // Hugging Face, so CI failures here mean code broke, not the network.
  const vocab = await loadVocab({ vocab: readFileSync(join(dirname(fileURLToPath(import.meta.url)), "fixtures/vocab.json")) });
  for (const [text, voice, ipa] of FIXTURES) {
    assert.deepEqual(await textToPhonemeIds(text, { voice, vocab }), ipaToPhonemeIds(ipa, vocab), `${voice}: ${text}`);
  }
});

// Hungarian sentences, numbers, and every letter/digraph, so uccharan produces
// the full set of Hungarian IPA symbols (same list as the Python test).
const HUNGARIAN_SAMPLES = [
  "Árvíztűrő tükörfúrógép.",
  "Egy hűtőházi hűtött hűtőpultnál ült.",
  "Jó estét kívánok, ön hogy van?",
  "A gyűjtőszekrényben több ezer cikkely.",
  "A kutya csontot ás, a dzsungelben dzsessz szól.",
  "A nyúl a lyukban ül, a tyúk tojást tojik.",
  "Ügyes vagy, örülök, hogy eljöttél.",
  "123, 45%, 2026. január 1.",
  "a á b c d e é f g h i í j k l m n o ó ö ő p q r s t u ú ü ű v w x y z " +
  "cs dz dzs gy ly ny sz ty zs",
];

test("committed vocab fixture covers all Hungarian IPA symbols", async () => {
  const vocab = await loadVocab({ vocab: readFileSync(join(dirname(fileURLToPath(import.meta.url)), "fixtures/vocab.json")) });
  const parts = [];
  for (const text of HUNGARIAN_SAMPLES) parts.push(await phonemize(text, { lang: "hu" }));
  const symbols = new Set(parts.join(""));
  // Guard against a vacuous pass if uccharan returns nothing usable.
  for (const ch of ["ø", "ɟ", "ɲ"]) assert.ok(symbols.has(ch), `uccharan hu did not produce ${ch}`);
  const missing = [...symbols].filter((ch) => !(ch in vocab));
  assert.deepEqual(missing, [], `vocab fixture is missing Hungarian IPA symbols: ${missing.join("")}`);
});

test("textToPhonemeIds supports Hungarian (lang: hu)", async () => {
  const vocab = await loadVocab({ vocab: readFileSync(join(dirname(fileURLToPath(import.meta.url)), "fixtures/vocab.json")) });
  // Expected IPA is uccharan (kokoro profile, hu) output, same in Python and npm.
  const ipa = "hˈɛlloː vˈilaːɡ!";
  assert.deepEqual(await textToPhonemeIds("Helló világ!", { lang: "hu", vocab }), ipaToPhonemeIds(ipa, vocab));
  await assert.rejects(textToPhonemeIds("Hello", { lang: "xx", vocab }), /Unsupported language/);
});

test("missing Hungarian pack gives a clear error naming language and pack path", () => {
  const indexUrl = pathToFileURL(join(root, "js/src/index.js")).href;
  const uccharanUrl = pathToFileURL(join(root, "js/node_modules/uccharan/index.js")).href;
  const code = `
    import { init } from ${JSON.stringify(uccharanUrl)};
    import { phonemize } from ${JSON.stringify(indexUrl)};
    init({ dataBaseUrl: "file:///tmp/chotu-no-pack/" });
    try {
      await phonemize("Helló világ!", { lang: "hu" });
      console.error("NO_ERROR");
      process.exit(2);
    } catch (e) {
      console.log(e.message);
    }
  `;
  const r = spawnSync(process.execPath, ["--input-type=module", "-e", code], {
    cwd: join(root, "js"),
    encoding: "utf8",
  });
  assert.equal(r.status, 0, r.stderr);
  assert.match(r.stdout, /Hungarian \(hu\)/);
  assert.match(r.stdout, /Pack path: (?:file:\/\/)?\/tmp\/chotu-no-pack\/hu\.ucd/);
  assert.match(r.stdout, /data\/hu\.ucd/);
  assert.match(r.stdout, /offline/i);
});

test("empty text throws", async () => {
  await assert.rejects(textToPhonemeIds("   ", { vocab: {} }), /empty/);
});

test("end-to-end: synth, phoneme synth parity, and stream", { skip: !e2eReady && "wasm or local .ctts model not built (npm run build:wasm)" }, async () => {
  const voicePath = join(root, "outputs/ctts/voices/af_bella.bin");
  const tts = await ChotuTTS.create({
    voice: "af_bella",
    modelBytes: readFileSync(modelPath),
    voiceBytes: readFileSync(voicePath),
  });

  const audio = await tts.synthesize("Hello world.");
  assert.ok(audio.length > 2400, `expected >100ms audio, got ${audio.length} samples`);
  assert.ok(audio.every((s) => Number.isFinite(s)), "audio contains NaN/Infinity");
  assert.ok(audio.some((s) => s !== 0), "audio is all silence");

  // App-side dictionary path: IPA for "Pathan" (en-us) must give the identical
  // waveform as going through text G2P.
  const viaText = await tts.synthesize("Pathan");
  const viaIpa = tts.synthesizePhonemes("pətˈɑn");
  assert.deepEqual([...viaIpa], [...viaText]);

  const chunks = [];
  for await (const c of tts.stream("Hello world, this is a streaming test.")) chunks.push(c);
  const streamed = chunks.reduce((n, c) => n + c.length, 0);
  assert.ok(chunks.length >= 1 && streamed > 2400, `stream yielded ${chunks.length} chunks / ${streamed} samples`);
});
