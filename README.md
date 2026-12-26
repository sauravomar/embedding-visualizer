# Embedding visualizer

Type text and watch it become tokens, IDs and vectors. It runs entirely in your browser, with no build step, server or API key.

![Screenshot of the visualizer](screenshot.png)

## What it shows

- **Tokens:** your text split into coloured GPT-2 tokens, as text or IDs.
- **Merges:** select a token to see how byte pair encoding built it, one merge at a time.
- **Vectors:** each word's 100 numbers as a coloured strip.
- **Map:** your words and their nearest neighbours in 2D.
- **Compare:** a similarity score for two texts, and a word-by-word grid.

## Run it

Open `index.html` in a browser.

To host it on GitHub Pages, open the repository's **Settings > Pages**, choose **Deploy from a branch**, and select `main` and `/ (root)`.

## Limits

- Tokens and word vectors come from two separate sources. A real embedding model uses one tokenizer and builds vectors from its tokens.
- Word vectors are fixed, so "bank" is the same in "river bank" and "bank loan".
- The word table covers about 15,000 common English words.
- A text's vector is the average of its words, without very common ones. Word order is ignored.

## Development

| File | Purpose |
|---|---|
| `core.js` | Tokenizer and vector maths |
| `app.js` | Drawing and events |
| `data/` | GPT-2 merges and word vectors |
| `tools/build_data.py` | Rebuilds `data/` |

Run the tests with Node 18 or later:

```
node --test
```

## Credits

- GPT-2 merges: [openai/gpt-2](https://github.com/openai/gpt-2), through the `gpt-3-encoder` npm package (MIT).
- Word vectors: [spaCy](https://github.com/explosion/spacy-models) `en_core_web_md` 3.7.1 (MIT). Its vectors are listed as CC0.

See `THIRD_PARTY.md` for the license notices. This project's own code is under the MIT license.
