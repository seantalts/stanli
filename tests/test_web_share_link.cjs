// Unit and integration tests for shareable web demo links (web/share_link.mjs
// and the share-link helpers embedded in web/index.html).
//
//   node tests/test_web_share_link.cjs [web/index.html] [web/share_link.mjs]
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const vm = require("node:vm");

const htmlPath = path.resolve(
    process.argv[2] || path.join(__dirname, "../web/index.html"));
const modPath = path.resolve(
    process.argv[3] || path.join(__dirname, "../web/share_link.mjs"));

let finished = false;
process.on("exit", (code) => {
  if (code === 0 && !finished) {
    console.error("test_web_share_link: exited before async tests finished");
    process.exitCode = 1;
  }
});

async function main() {
  const Share = await import(pathToFileURL(modPath).href);

  // 1. Round-trip with compression (default) and omitted default opts.
  const eightSchoolsCode = [
    "data {",
    "  int<lower=0> J;",
    "  array[J] real y;",
    "  array[J] real<lower=0> sigma;",
    "}",
    "parameters {",
    "  real mu;",
    "  real<lower=0> tau;",
    "  vector[J] eta;",
    "}",
    "model {",
    "  mu ~ normal(0, 5);",
    "  tau ~ cauchy(0, 5);",
    "  eta ~ std_normal();",
    "  y ~ normal(mu + tau * eta, sigma);",
    "}",
  ].join("\n");
  const eightSchoolsData = JSON.stringify({
    J: 8,
    y: [28, 8, -3, 7, -1, 1, 18, 12],
    sigma: [15, 10, 16, 11, 9, 11, 10, 18],
  }, null, 2);

  const enc1 = await Share.encodeSharePayload({
    code: eightSchoolsCode,
    data: eightSchoolsData,
    name: "eight_schools",
    opts: { ...Share.DEFAULT_OPTS },
  });
  assert.ok(enc1.hash.startsWith("#s="));
  assert.equal(enc1.compressed, true);
  assert.ok(enc1.encodedChars < enc1.rawBytes * 1.1,
            `expected deflate-raw compression: ${enc1.encodedChars} vs ${enc1.rawBytes}`);
  assert.equal(enc1.warnLong, false);

  const extracted = Share.extractShareParam(
      `https://seantalts.github.io/stanli/${enc1.hash}`);
  assert.equal(extracted, enc1.param);
  assert.equal(Share.extractShareParam("#model=eight_schools"), null);
  assert.equal(Share.extractShareParam(""), null);

  const dec1 = await Share.decodeShareParam(extracted);
  assert.equal(dec1.v, 1);
  assert.equal(dec1.code, eightSchoolsCode);
  assert.equal(dec1.data, eightSchoolsData);
  assert.equal(dec1.name, "eight_schools");
  assert.deepEqual(dec1.opts, Share.DEFAULT_OPTS);
  assert.equal(dec1.focus, null);

  // 2. Non-default options, Unicode comments/data, and reserved focus field.
  const unicodeCode = "// μ prior — café αβγ\nparameters { real mu; }\nmodel { mu ~ normal(0, 1); }\n";
  const enc2 = await Share.encodeSharePayload({
    code: unicodeCode,
    data: "{}",
    opts: {
      sampler: "walnuts",
      chains: 2,
      warmup: 250,
      samples: 500,
      seed: 42,
      maxerr: 0.25,
      initmethod: "pathfinder",
      pfiterations: 500,
      pfelbodraws: 15,
      pfhistory: 8,
      pfradius: 1.5,
    },
    focus: { group: "theta" },
  });
  const dec2 = await Share.decodeShareParam(Share.extractShareParam(enc2.hash));
  assert.equal(dec2.code, unicodeCode);
  assert.equal(dec2.data, "{}");
  assert.equal(dec2.name, null);
  assert.equal(dec2.opts.sampler, "walnuts");
  assert.equal(dec2.opts.chains, 2);
  assert.equal(dec2.opts.warmup, 250);
  assert.equal(dec2.opts.samples, 500);
  assert.equal(dec2.opts.seed, 42);
  assert.equal(dec2.opts.maxerr, 0.25);
  assert.equal(dec2.opts.initmethod, "pathfinder");
  assert.equal(dec2.opts.pfiterations, 500);
  assert.equal(dec2.opts.pfelbodraws, 15);
  assert.equal(dec2.opts.pfhistory, 8);
  assert.equal(dec2.opts.pfradius, 1.5);
  assert.equal(dec2.opts.delta, Share.DEFAULT_OPTS.delta);
  assert.deepEqual(dec2.focus, { group: "theta" });

  // 3. Uncompressed raw fallback codec (0x00) round-trips identically.
  const encRaw = await Share.encodeSharePayload(
      { code: "parameters { real x; } model { x ~ std_normal(); }", data: "" },
      { compress: false });
  assert.equal(encRaw.compressed, false);
  const decRaw = await Share.decodeShareParam(encRaw.param);
  assert.equal(decRaw.code, "parameters { real x; } model { x ~ std_normal(); }");
  assert.equal(decRaw.data, "");

  // 4. Large repetitive data compresses heavily and still round-trips.
  const bigData = JSON.stringify({
    N: 1000,
    y: Array.from({ length: 1000 }, (_, i) => (i % 10) * 0.5),
  });
  const encBig = await Share.encodeSharePayload({ code: eightSchoolsCode, data: bigData });
  assert.equal(encBig.compressed, true);
  assert.ok(encBig.encodedChars < bigData.length / 2,
            `expected strong compression on big JSON: ${encBig.encodedChars} vs ${bigData.length}`);
  const decBig = await Share.decodeShareParam(encBig.param);
  assert.equal(decBig.data, bigData);

  // 5. Invalid/malformed option values fall back to defaults cleanly.
  assert.equal(Share.compactOpts({ ...Share.DEFAULT_OPTS }), undefined);
  assert.deepEqual(Share.normalizeOpts({
    sampler: "bogus",
    chains: -3,
    warmup: 1.5,
    samples: 0,
    delta: 1.5,
    maxerr: 0,
    initmethod: "invalid",
    pfradius: -1,
  }), Share.DEFAULT_OPTS);

  // 6. Error handling for bad/corrupt/unsupported/oversized payloads.
  await assert.rejects(() => Share.decodeShareParam(""), /empty/);
  await assert.rejects(() => Share.decodeShareParam("not valid!!"), /invalid characters/);
  await assert.rejects(() => Share.decodeShareParam("A"), /truncated/);
  // Unknown codec byte 0x09.
  const badCodec = Share.bytesToBase64Url(new Uint8Array([9, 123, 125]));
  await assert.rejects(() => Share.decodeShareParam(badCodec), /unsupported shared link encoding/);
  // Corrupt deflate stream (codec byte 0x01 + garbage).
  const badDeflate = Share.bytesToBase64Url(new Uint8Array([1, 255, 255, 255, 255]));
  await assert.rejects(() => Share.decodeShareParam(badDeflate), /decompress/);
  // Unsupported schema version.
  const badVerBytes = new TextEncoder().encode(JSON.stringify({ v: 99, code: "", data: "" }));
  const badVer = new Uint8Array(1 + badVerBytes.length);
  badVer[0] = Share.CODEC_RAW;
  badVer.set(badVerBytes, 1);
  await assert.rejects(() => Share.decodeShareParam(Share.bytesToBase64Url(badVer)),
                       /unsupported shared link version/);
  // Decompression size cap guard.
  const bomb = JSON.stringify({ v: 1, code: "a".repeat(20000), data: "" });
  const bombEnc = await Share.encodeSharePayload({ code: "a".repeat(20000), data: "" });
  assert.ok(bomb.length > 20000);
  await assert.rejects(() => Share.decodeShareParam(bombEnc.param, { maxBytes: 1024 }),
                       /size limit/);

  // 7. Page integration check: extract readShareState / applyShareState from
  // web/index.html and verify round-trip through the page's exact DOM bindings.
  const page = fs.readFileSync(htmlPath, "utf8");
  assert.ok(page.includes('id="share"'), "web/index.html missing #share button");
  assert.ok(page.includes('import * as ShareLink from "./share_link.mjs";'),
            "web/index.html missing share_link.mjs import");
  const script = /<script type="module">\n([\s\S]*?)\n<\/script>/.exec(page)[1];
  const extract = (name) => {
    const lines = script.split("\n");
    const k = lines.findIndex((l) => l.startsWith(`function ${name}(`) ||
        l.startsWith(`async function ${name}(`));
    assert.ok(k >= 0, `web/index.html missing ${name}`);
    const end = lines.findIndex((l, i) => i >= k && l === "}");
    return lines.slice(k, end + 1).join("\n");
  };
  const els = {};
  for (const id of ["sampler", "chains", "warmup", "samples", "seed", "delta",
                    "maxerr", "initmethod", "pfiterations", "pfelbodraws",
                    "pfhistory", "pfradius", "data", "err", "note"]) {
    els[id] = { value: "", textContent: "", innerHTML: "" };
  }
  els.sampler.value = "nuts";
  els.chains.value = "4";
  els.warmup.value = "1000";
  els.samples.value = "1000";
  els.seed.value = "1";
  els.delta.value = "0.8";
  els.maxerr.value = "0.5";
  els.initmethod.value = "random";
  els.pfiterations.value = "1000";
  els.pfelbodraws.value = "25";
  els.pfhistory.value = "5";
  els.pfradius.value = "2";
  const codeEl = { value: "" };
  const boxEl = { value: "eight_schools" };
  let samplerUpdated = 0;
  let closedList = 0;
  const ctx = vm.createContext({
    $: (id) => els[id],
    code: codeEl,
    box: boxEl,
    selected: { name: "eight_schools" },
    ShareLink: Share,
    setCode: (v) => { codeEl.value = v; },
    closeList: () => { ++closedList; },
    updateSamplerControls: () => { ++samplerUpdated; },
    esc: (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;"),
  });
  vm.runInContext(
      extract("readShareState") + "\n" + extract("applyShareState") +
      "\nthis.api = { readShareState, applyShareState, getSelected: () => selected };",
      ctx);

  codeEl.value = eightSchoolsCode;
  els.data.value = eightSchoolsData;
  els.sampler.value = "pathfinder";
  els.seed.value = "7";
  const snap = ctx.api.readShareState();
  const pageEnc = await Share.encodeSharePayload(snap);
  const pageDec = await Share.decodeShareParam(Share.extractShareParam(pageEnc.hash));

  // Reset DOM to different values, then apply decoded state.
  codeEl.value = "";
  els.data.value = "";
  els.sampler.value = "nuts";
  els.seed.value = "1";
  ctx.api.applyShareState(pageDec);
  assert.equal(codeEl.value, eightSchoolsCode);
  assert.equal(els.data.value, eightSchoolsData);
  assert.equal(els.sampler.value, "pathfinder");
  assert.equal(String(els.seed.value), "7");
  assert.equal(ctx.api.getSelected(), null);
  assert.equal(boxEl.value, "");
  assert.equal(samplerUpdated, 1);
  assert.equal(closedList, 1);
  assert.ok(els.note.innerHTML.includes("eight_schools"));

  // Verify formatByteCount.
  assert.equal(Share.formatByteCount(512), "512 B");
  assert.equal(Share.formatByteCount(2048), "2.0 KB");

  finished = true;
  console.log("test_web_share_link: ok");
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
