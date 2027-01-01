// Self-contained shareable links for the browser demo.
//
// Encodes the user's Stan model, JSON data, and any non-default sampler
// settings into a `#s=<base64url>` URL hash fragment so links work purely
// client-side on static hosting with no server storage.
//
// Wire format inside `#s=<base64url>`:
//   byte 0: codec flag (0 = raw UTF-8 JSON, 1 = deflate-raw UTF-8 JSON)
//   bytes 1..: payload bytes
//
// JSON payload (version 2; version 1 decoded for backward compatibility with
// legacy default maxerr = 0.5):
//   {
//     v: 2,
//     code: string,        // Stan model source
//     data: string,        // data.json text
//     name?: string,       // optional preset/model display label
//     opts?: { ... },      // only non-default sampler settings
//     focus?: {            // optional auto-run + plot deep link
//       param?: string,    // leaf column name (e.g. "mu" or "theta.3")
//       group?: string,    // container group label (e.g. "theta")
//       page?: number,     // 0-based caterpillar page when > 0
//       filter?: string,   // parameter filter query
//       run?: boolean,     // true to auto-run sampling on load
//     },
//   }

export const SHARE_VERSION = 2;
export const SHARE_PARAM = "s";
export const CODEC_RAW = 0;
export const CODEC_DEFLATE_RAW = 1;
export const WARN_HASH_CHARS = 32768;
export const MAX_DECODE_BYTES = 4 * 1024 * 1024;
export const MAX_CHAINS = 32;

export const VALID_SAMPLERS = new Set([
  "nuts", "walnuts", "both", "pathfinder", "nutspf",
]);
export const VALID_INIT_METHODS = new Set(["random", "pathfinder"]);

export const DEFAULT_OPTS = Object.freeze({
  sampler: "nuts",
  chains: 4,
  warmup: 1000,
  samples: 1000,
  seed: 1,
  delta: 0.8,
  maxerr: 2,
  initmethod: "random",
  pfiterations: 1000,
  pfelbodraws: 25,
  pfhistory: 5,
  pfradius: 2,
});

// Version 1 links omitted maxerr when it equaled the legacy demo default 0.5.
export const LEGACY_V1_DEFAULT_OPTS = Object.freeze({
  ...DEFAULT_OPTS,
  maxerr: 0.5,
});

const INT_OPT_RULES = {
  chains: { min: 1, max: MAX_CHAINS },
  warmup: { min: 0 },
  samples: { min: 1 },
  seed: { min: -2147483648, max: 4294967295 },
  pfiterations: { min: 1 },
  pfelbodraws: { min: 1 },
  pfhistory: { min: 1 },
};

const FLOAT_OPT_RULES = {
  delta: { min: 0, max: 1, exclusiveMin: true, exclusiveMax: true },
  maxerr: { min: 0, exclusiveMin: true },
  pfradius: { min: 0 },
};

function sanitizeOptValue(key, raw) {
  if (raw == null || raw === "") return undefined;
  if (key === "sampler") {
    const s = String(raw);
    return VALID_SAMPLERS.has(s) ? s : undefined;
  }
  if (key === "initmethod") {
    const s = String(raw);
    return VALID_INIT_METHODS.has(s) ? s : undefined;
  }
  if (Object.prototype.hasOwnProperty.call(INT_OPT_RULES, key)) {
    const n = Number(raw);
    const rule = INT_OPT_RULES[key];
    if (!Number.isInteger(n)) return undefined;
    if (rule.min != null && n < rule.min) return undefined;
    if (rule.max != null && n > rule.max) return undefined;
    return n;
  }
  if (Object.prototype.hasOwnProperty.call(FLOAT_OPT_RULES, key)) {
    const n = Number(raw);
    const rule = FLOAT_OPT_RULES[key];
    if (!Number.isFinite(n)) return undefined;
    if (rule.min != null && (rule.exclusiveMin ? n <= rule.min : n < rule.min))
      return undefined;
    if (rule.max != null && (rule.exclusiveMax ? n >= rule.max : n > rule.max))
      return undefined;
    return n;
  }
  return undefined;
}

// Keep only valid, non-default options so default links stay compact.
export function compactOpts(opts) {
  if (!opts || typeof opts !== "object") return undefined;
  const out = {};
  let count = 0;
  for (const key of Object.keys(DEFAULT_OPTS)) {
    const val = sanitizeOptValue(key, opts[key]);
    if (val !== undefined && val !== DEFAULT_OPTS[key]) {
      out[key] = val;
      ++count;
    }
  }
  return count > 0 ? out : undefined;
}

// Merge decoded partial options onto `defaults` with full validation.
export function normalizeOpts(opts, defaults = DEFAULT_OPTS) {
  const out = { ...defaults };
  if (!opts || typeof opts !== "object") return out;
  for (const key of Object.keys(DEFAULT_OPTS)) {
    const val = sanitizeOptValue(key, opts[key]);
    if (val !== undefined) out[key] = val;
  }
  return out;
}

// Keep only valid, non-empty focus fields so links without focus stay compact.
export function compactFocus(focus) {
  if (!focus || typeof focus !== "object" || Array.isArray(focus))
    return undefined;
  const out = {};
  const param = typeof focus.param === "string" ? focus.param.trim().slice(0, 200) : "";
  const group = typeof focus.group === "string" ? focus.group.trim().slice(0, 200) : "";
  const filter = typeof focus.filter === "string" ? focus.filter.trim().slice(0, 120) : "";
  if (param) {
    out.param = param;
  } else if (group) {
    out.group = group;
    const page = Number(focus.page);
    if (Number.isInteger(page) && page > 0 && page < 100000) out.page = page;
  }
  if (filter) out.filter = filter;
  const hasTarget = Boolean(out.param || out.group || out.filter);
  const run = focus.run === true || (focus.run !== false && hasTarget);
  if (run) out.run = true;
  else if (!hasTarget) return undefined;
  return out;
}

export function normalizeFocus(focus) {
  const c = compactFocus(focus);
  if (!c) return null;
  return {
    param: c.param || null,
    group: c.group || null,
    page: c.page || 0,
    filter: c.filter || "",
    run: c.run === true,
  };
}

export function bytesToBase64Url(bytes) {
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export function base64UrlToBytes(str) {
  if (typeof str !== "string" || !str.length)
    throw new Error("empty shared link payload");
  if (!/^[A-Za-z0-9_-]+$/.test(str))
    throw new Error("invalid characters in shared link payload");
  const mod = str.length % 4;
  if (mod === 1) throw new Error("truncated shared link payload");
  const padded = str.replace(/-/g, "+").replace(/_/g, "/") +
      (mod === 0 ? "" : "=".repeat(4 - mod));
  let bin;
  try {
    bin = atob(padded);
  } catch {
    throw new Error("malformed base64 in shared link payload");
  }
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; ++i) out[i] = bin.charCodeAt(i);
  return out;
}

async function readStreamCapped(stream, maxBytes) {
  const reader = stream.getReader();
  const chunks = [];
  let total = 0;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel();
        throw new Error("shared link payload exceeds size limit");
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}

async function deflateRaw(bytes) {
  const cs = new CompressionStream("deflate-raw");
  const writer = cs.writable.getWriter();
  const writeDone = writer.write(bytes).then(() => writer.close());
  const [compressed] = await Promise.all([
    readStreamCapped(cs.readable, MAX_DECODE_BYTES),
    writeDone,
  ]);
  return compressed;
}

async function inflateRaw(bytes, maxBytes = MAX_DECODE_BYTES) {
  const ds = new DecompressionStream("deflate-raw");
  const writer = ds.writable.getWriter();
  const writeDone = writer.write(bytes).then(() => writer.close()).catch(() => {});
  let inflated;
  try {
    inflated = await readStreamCapped(ds.readable, maxBytes);
  } catch (e) {
    await writeDone;
    if (e && String(e.message).includes("size limit")) throw e;
    throw new Error("could not decompress shared link payload");
  }
  await writeDone;
  return inflated;
}

// Extract the `#s=...` parameter from a hash string or full URL, or null.
export function extractShareParam(hashOrUrl) {
  if (typeof hashOrUrl !== "string" || !hashOrUrl) return null;
  let hash = hashOrUrl;
  const idx = hash.indexOf("#");
  if (idx >= 0) hash = hash.slice(idx + 1);
  if (!hash) return null;
  const val = new URLSearchParams(hash).get(SHARE_PARAM);
  return val != null && val.length > 0 ? val : null;
}

export async function encodeSharePayload(state, { compress = true } = {}) {
  if (!state || typeof state !== "object")
    throw new Error("share state must be an object");
  const payload = {
    v: SHARE_VERSION,
    code: typeof state.code === "string" ? state.code : "",
    data: typeof state.data === "string" ? state.data : "",
  };
  if (typeof state.name === "string" && state.name.trim())
    payload.name = state.name.trim().slice(0, 120);
  const opts = compactOpts(state.opts);
  if (opts) payload.opts = opts;
  const focus = compactFocus(state.focus);
  if (focus) payload.focus = focus;

  const rawBytes = new TextEncoder().encode(JSON.stringify(payload));
  let codec = CODEC_RAW;
  let body = rawBytes;
  if (compress && typeof CompressionStream === "function") {
    try {
      const deflated = await deflateRaw(rawBytes);
      if (deflated.byteLength < rawBytes.byteLength) {
        codec = CODEC_DEFLATE_RAW;
        body = deflated;
      }
    } catch {
      // Fall back to uncompressed UTF-8 if stream compression fails.
    }
  }
  const framed = new Uint8Array(1 + body.byteLength);
  framed[0] = codec;
  framed.set(body, 1);
  const param = bytesToBase64Url(framed);
  const hash = `#${SHARE_PARAM}=${param}`;
  return {
    hash,
    param,
    compressed: codec === CODEC_DEFLATE_RAW,
    rawBytes: rawBytes.byteLength,
    encodedChars: hash.length,
    warnLong: hash.length > WARN_HASH_CHARS,
  };
}

export async function decodeShareParam(param, { maxBytes = MAX_DECODE_BYTES } = {}) {
  const framed = base64UrlToBytes(param);
  if (framed.byteLength < 2)
    throw new Error("truncated shared link payload");
  const codec = framed[0];
  const body = framed.subarray(1);
  let jsonBytes;
  if (codec === CODEC_RAW) {
    if (body.byteLength > maxBytes)
      throw new Error("shared link payload exceeds size limit");
    jsonBytes = body;
  } else if (codec === CODEC_DEFLATE_RAW) {
    if (typeof DecompressionStream !== "function")
      throw new Error("this browser cannot decompress shared links");
    jsonBytes = await inflateRaw(body, maxBytes);
  } else {
    throw new Error(`unsupported shared link encoding (${codec})`);
  }
  let parsed;
  try {
    parsed = JSON.parse(new TextDecoder().decode(jsonBytes));
  } catch {
    throw new Error("shared link does not contain valid JSON");
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed))
    throw new Error("shared link payload must be a JSON object");
  if (parsed.v !== 1 && parsed.v !== SHARE_VERSION)
    throw new Error(`unsupported shared link version (${String(parsed.v)})`);
  if (typeof parsed.code !== "string" || typeof parsed.data !== "string")
    throw new Error("shared link is missing model code or data");
  const defaults = parsed.v === 1 ? LEGACY_V1_DEFAULT_OPTS : DEFAULT_OPTS;
  return {
    v: parsed.v,
    code: parsed.code,
    data: parsed.data,
    name: typeof parsed.name === "string" && parsed.name.trim()
        ? parsed.name.trim().slice(0, 120) : null,
    opts: normalizeOpts(parsed.opts, defaults),
    focus: normalizeFocus(parsed.focus),
  };
}

export function formatByteCount(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}
