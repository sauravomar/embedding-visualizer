const test = require("node:test");
const assert = require("node:assert");
require("../data/merges.js");
require("../data/vectors.js");
const { Tokenizer, Vectors, cosine, flatten } = require("../core.js");

const tok = new Tokenizer(globalThis.GPT2_MERGES);
const vec = new Vectors(globalThis.WORD_VECTORS);
const ids = (text) => tok.encode(text).map((t) => t.id);

test("matches known GPT-2 token IDs", () => {
  assert.deepStrictEqual(ids("Hello world"), [15496, 995]);
  assert.deepStrictEqual(ids("Hello, world!"), [15496, 11, 995, 0]);
});

test("tokens join back into the text", () => {
  for (const text of ["The cat's  milk\n\n", "x = 10_000;", "café naïve", ""])
    assert.strictEqual(tok.encode(text).map((t) => t.text).join(""), text);
});

test("partial characters are shown as bytes", () => {
  assert.match(tok.encode("🧠").map((t) => t.text).join(""), /<[0-9A-F]{2}>/);
});

test("merging ends at the encoded tokens", () => {
  const stages = tok.stages(" embeddings");
  assert.strictEqual(stages[0].parts.length, 11);
  assert.strictEqual(stages.at(-1).parts.length, tok.encode(" embeddings").length);
});

test("related words are closer", () => {
  const near = (a, b) => cosine(vec.get(a), vec.get(b));
  assert.ok(near("cat", "dog") > near("cat", "car"));
  assert.ok(near("king", "queen") > near("king", "pizza"));
});

test("related sentences are closer", () => {
  const v = (s) => vec.average(vec.useful(s));
  const a = v("The cat drinks milk");
  assert.ok(cosine(a, v("A dog drinks water")) > cosine(a, v("The truck needs a new engine")));
});

test("flatten returns finite points", () => {
  for (const words of [["cat"], ["cat", "cat"], ["cat", "dog", "car"]])
    assert.ok(flatten(words.map((w) => vec.get(w))).flat().every(Number.isFinite));
});
