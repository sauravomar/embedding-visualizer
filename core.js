// Tokenizer and vector maths. No DOM code here, so it also runs in Node.
(function (root) {
  "use strict";

  // ---------- GPT-2 tokenizer (byte pair encoding) ----------

  // GPT-2 writes each byte as a printable character. The order of this list
  // is also the order of token IDs 0 to 255.
  const byteOrder = [];
  for (const [from, to] of [[33, 126], [161, 172], [174, 255]])
    for (let b = from; b <= to; b++) byteOrder.push(b);
  const charOf = {};
  byteOrder.forEach((b) => (charOf[b] = String.fromCharCode(b)));
  for (let b = 0, extra = 0; b < 256; b++)
    if (!(b in charOf)) {
      charOf[b] = String.fromCharCode(256 + extra++);
      byteOrder.push(b);
    }
  const byteOf = new Map(Object.entries(charOf).map(([b, c]) => [c, +b]));

  const CHUNKS = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
  const utf8 = new TextEncoder();

  class Tokenizer {
    constructor(mergeText) {
      const merges = mergeText.split("\n");
      this.rank = new Map(merges.map((m, i) => [m, i]));
      this.ids = new Map(byteOrder.map((b, i) => [charOf[b], i]));
      // Each merge creates the next ID: 256, 257, 258, ...
      merges.forEach((m, i) => this.ids.set(m.replace(" ", ""), 256 + i));
    }

    // Returns every stage of merging, from single bytes to final tokens.
    stages(chunk) {
      let parts = [...utf8.encode(chunk)].map((b) => charOf[b]);
      const stages = [{ parts }];
      while (parts.length > 1) {
        let best = null, bestRank = Infinity;
        for (let i = 0; i + 1 < parts.length; i++) {
          const rank = this.rank.get(parts[i] + " " + parts[i + 1]);
          if (rank !== undefined && rank < bestRank) {
            bestRank = rank;
            best = [parts[i], parts[i + 1]];
          }
        }
        if (!best) break;
        const next = [];
        for (let i = 0; i < parts.length; i++) {
          if (parts[i] === best[0] && parts[i + 1] === best[1]) {
            next.push(best[0] + best[1]);
            i++;
          } else next.push(parts[i]);
        }
        parts = next;
        stages.push({ parts, merged: best[0] + best[1], id: 256 + bestRank });
      }
      return stages;
    }

    encode(text) {
      const tokens = [];
      for (const [chunk] of text.matchAll(CHUNKS)) {
        const parts = this.stages(chunk).at(-1).parts;
        for (const part of parts)
          tokens.push({ id: this.ids.get(part), text: Tokenizer.readable(part), chunk });
      }
      return tokens;
    }

    // Turns GPT-2's internal characters back into text. A token that holds
    // only part of a character is shown as its bytes.
    static readable(part) {
      const bytes = Uint8Array.from(part, (c) => byteOf.get(c));
      try {
        return new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes);
      } catch {
        return [...bytes].map((b) => `<${b.toString(16).toUpperCase().padStart(2, "0")}>`).join("");
      }
    }
  }

  // ---------- Word vectors ----------

  const dot = (a, b) => {
    let sum = 0;
    for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
    return sum;
  };
  const cosine = (a, b) => dot(a, b) / (Math.sqrt(dot(a, a) * dot(b, b)) || 1);

  // Words so common that they say little about the topic.
  const COMMON = new Set(
    ("a an and are as at be been but by can could did do does for from had has have he her his how i in is it its me my " +
     "no not of on or our she so that the their them there they this to us was we were what when where which while who why " +
     "will with would you your").split(" "));

  class Vectors {
    constructor({ dims, scale, words, bytes }) {
      this.dims = dims;
      this.words = words.split(" ");
      this.row = new Map(this.words.map((w, i) => [w, i]));
      const raw = Int8Array.from(atob(bytes), (c) => c.charCodeAt(0));
      this.table = Float32Array.from(raw, (x) => x * scale);
    }
    has(word) { return this.row.has(word); }
    get(word) {
      const start = this.row.get(word) * this.dims;
      return this.table.subarray(start, start + this.dims);
    }
    split(text) { return text.toLowerCase().match(/[\p{L}\p{M}\p{N}]+/gu) || []; }

    // The words that count towards a sentence vector: known, and not too common
    // unless there is nothing else.
    useful(text) {
      const known = this.split(text).filter((w) => this.has(w));
      const rare = known.filter((w) => !COMMON.has(w));
      return rare.length ? rare : known;
    }
    average(words) {
      const sum = new Float32Array(this.dims);
      for (const w of words) this.get(w).forEach((x, i) => (sum[i] += x / words.length));
      return sum;
    }
    nearest(word, count) {
      const target = this.get(word);
      return this.words
        .map((w) => ({ word: w, score: w === word ? -2 : cosine(target, this.get(w)) }))
        .sort((a, b) => b.score - a.score)
        .slice(0, count);
    }
  }

  // Squeezes long vectors to 2 numbers (PCA by power iteration) for drawing.
  function flatten(vectors) {
    const n = vectors.length, dims = vectors[0].length;
    const mean = new Float64Array(dims);
    vectors.forEach((v) => v.forEach((x, i) => (mean[i] += x / n)));
    const rows = vectors.map((v) => Float64Array.from(v, (x, i) => x - mean[i]));
    const axes = [];
    for (let a = 0; a < 2; a++) {
      let axis = Float64Array.from({ length: dims }, (_, i) => Math.sin(i * (a + 1) + 1));
      for (let step = 0; step < 80; step++) {
        const next = new Float64Array(dims);
        for (const r of rows) {
          const s = dot(r, axis);
          for (let i = 0; i < dims; i++) next[i] += s * r[i];
        }
        for (const old of axes) {
          const s = dot(next, old);
          for (let i = 0; i < dims; i++) next[i] -= s * old[i];
        }
        const size = Math.sqrt(dot(next, next)) || 1;
        axis = next.map((x) => x / size);
      }
      axes.push(axis);
    }
    return rows.map((r) => [dot(r, axes[0]), dot(r, axes[1])]);
  }

  const api = { Tokenizer, Vectors, cosine, flatten, COMMON };
  root.Embed = api;
  if (typeof module !== "undefined") module.exports = api;
})(globalThis);
