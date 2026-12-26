{
  const { Tokenizer, Vectors, cosine, flatten, COMMON } = Embed;
  const tokenizer = new Tokenizer(GPT2_MERGES);
  const vectors = new Vectors(WORD_VECTORS);
  const MAX_WORDS = 12;

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
  const visible = (s) => s.replace(/ /g, "␣").replace(/\n/g, "↵").replace(/\t/g, "⇥");
  const plural = (n, word) => `${n.toLocaleString()} ${word}${n === 1 ? "" : "s"}`;

  const EXAMPLES = {
    "Animals and vehicles": "The dog and the cat chase a rabbit while a truck and a bus wait in traffic.",
    "Long words": "Unbelievable tokenization of antidisestablishmentarianism.",
    "Hindi and emoji": "नमस्ते दुनिया! Hello world 🧠",
    "Code": "for (let i = 0; i < 10; i++) {\n  console.log(i);\n}",
  };
  const PAIRS = {
    "Same topic": ["How do I reset my password?", "I can't log in to my account"],
    "Different topics": ["How do I reset my password?", "Best pizza in Mumbai"],
    "Opposite feelings": ["I love this phone", "I hate this phone"],
  };

  let tokens = [], selected = 0, showIds = false, words = [], focus = "";

  // ---------- Tokens ----------

  function drawTokens() {
    const text = $("text").value;
    $("count").textContent = `${plural(tokens.length, "token")}, ${plural([...text].length, "character")}`;
    $("tokens").classList.toggle("ids", showIds);
    $("tokens").innerHTML = tokens
      .map((t, i) => {
        const label = showIds ? t.id : esc(t.text).replace(/\n/g, "↵\n");
        return `<button class="token c${i % 5}" data-i="${i}" aria-pressed="${i === selected}" ` +
          `title="ID ${t.id}">${label}</button>`;
      })
      .join("");
  }

  function drawMerges() {
    const token = tokens[selected];
    $("merges").innerHTML = "";
    if (!token) {
      $("merge-intro").textContent = "Type some text to begin.";
      return;
    }
    const stages = tokenizer.stages(token.chunk);
    const chunk = visible(token.chunk);
    $("merge-intro").textContent =
      stages.length > 1
        ? `“${chunk}” starts as single bytes. The rule learned earliest is always applied first, and IDs were handed out in that same order. ␣ marks a space.`
        : `“${chunk}” is already in the vocabulary as a single byte, so there is nothing to merge.`;
    $("merges").innerHTML = stages
      .map(({ parts, merged, id }) => {
        const pieces = parts
          .map((p) => `<span class="${p === merged ? "new" : ""}">${esc(visible(Tokenizer.readable(p)))}</span>`)
          .join("");
        const note = merged
          ? `Merged into “${esc(visible(Tokenizer.readable(merged)))}”, ID ${id}`
          : plural(parts.length, "byte");
        return `<li><div class="pieces">${pieces}</div><small>${note}</small></li>`;
      })
      .join("");
  }

  // ---------- Vectors ----------

  // Red for negative, grey for zero, blue for positive.
  const colour = (x) =>
    `color-mix(in srgb, var(${x < 0 ? "--neg" : "--pos"}) ${Math.round(Math.min(1, Math.abs(x) / 0.25) * 100)}%, var(--zero))`;

  function drawStrips() {
    $("strips").innerHTML = words
      .map((w) => {
        const cells = Array.from(vectors.get(w), (x) => `<i style="background:${colour(x)}"></i>`).join("");
        return `<div class="strip" data-word="${esc(w)}"><b>${esc(w)}</b><div class="cells">${cells}</div></div>`;
      })
      .join("") || "<p>None of these words are in the English word table.</p>";

    const all = [...new Set(vectors.split($("text").value))];
    const missing = all.filter((w) => !vectors.has(w));
    const extra = all.filter((w) => vectors.has(w) && !COMMON.has(w)).length - words.length;
    const notes = [];
    if (missing.length) notes.push(`Not in the table: ${missing.slice(0, 8).join(", ")}${missing.length > 8 ? "…" : ""}.`);
    if (extra > 0) notes.push(`Showing the first ${MAX_WORDS} words.`);
    if (words.some((w) => !COMMON.has(w)) && all.some((w) => COMMON.has(w)))
      notes.push("Very common words such as “the” are left out.");
    $("missing").textContent = notes.join(" ");
  }

  // ---------- Map ----------

  function drawMap() {
    const svg = $("map");
    svg.innerHTML = "";
    if (!words.length) return;
    const seen = new Set(words);
    const points = words.map((word) => ({ word, own: true }));
    for (const w of words)
      for (const n of vectors.nearest(w, 4))
        if (!seen.has(n.word)) {
          seen.add(n.word);
          points.push({ word: n.word, own: false });
        }

    const flat = flatten(points.map((p) => vectors.get(p.word)));
    const W = svg.clientWidth, H = svg.clientHeight, padX = 56, padY = 32;
    const range = (axis) => {
      const v = flat.map((p) => p[axis]);
      const low = Math.min(...v);
      return [low, Math.max(...v) - low || 1];
    };
    const [x0, xs] = range(0), [y0, ys] = range(1);
    points.forEach((p, i) => {
      p.x = padX + ((flat[i][0] - x0) / xs) * (W - 2 * padX);
      p.y = padY + ((flat[i][1] - y0) / ys) * (H - 2 * padY);
      p.r = p.own ? 8 : 4;
    });

    // Put each label in the first free spot around its dot. A small dot whose
    // label has no room keeps only its tooltip.
    const taken = points.map((p) => [p.x - p.r, p.y - p.r, p.x + p.r, p.y + p.r]);
    const labels = [];
    for (const p of points) {
      const w = p.word.length * (p.own ? 9 : 7.4), h = p.own ? 18 : 15, gap = p.r + 4;
      const spots = [
        [p.x + gap, p.y - h / 2], [p.x - gap - w, p.y - h / 2],
        [p.x - w / 2, p.y - gap - h], [p.x - w / 2, p.y + gap],
        [p.x + gap, p.y - gap - h], [p.x + gap, p.y + gap],
      ].filter(([x]) => x >= 4 && x + w <= W - 4);
      const free = spots.find(([x, y]) =>
        taken.every(([a, b, c, d]) => x > c || x + w < a || y > d || y + h < b));
      const spot = free || (p.own && spots[0]);
      if (!spot) continue;
      taken.push([spot[0], spot[1], spot[0] + w, spot[1] + h]);
      labels.push(`<text class="${p.own ? "" : "small"}" x="${spot[0]}" y="${spot[1] + h * 0.78}">${esc(p.word)}</text>`);
    }
    svg.innerHTML =
      points
        .slice()
        .reverse()
        .map((p) => `<circle class="${p.own ? "" : "small"}" data-word="${esc(p.word)}" cx="${p.x}" cy="${p.y}" r="${p.r}"><title>${esc(p.word)}</title></circle>`)
        .join("") + labels.join("");
  }

  function drawNear() {
    if (!focus) {
      $("near").innerHTML = "";
      return;
    }
    $("near").innerHTML = vectors
      .nearest(focus, 8)
      .map(({ word, score }) =>
        `<div class="bar"><span>${esc(word)}</span><i style="width:${Math.max(0, score) * 100}%"></i><span>${score.toFixed(2)}</span></div>`)
      .join("");
  }

  function setFocus(word) {
    if (![...$("focus").options].some((o) => o.value === word)) $("focus").add(new Option(word, word));
    $("focus").value = focus = word;
    drawNear();
  }

  // ---------- Compare ----------

  function drawCompare() {
    const a = [...new Set(vectors.useful($("a").value))];
    const b = [...new Set(vectors.useful($("b").value))];
    if (!a.length || !b.length) {
      $("score").textContent = "–";
      $("verdict").textContent = "Each text needs at least one known English word.";
      $("grid").innerHTML = $("used").textContent = "";
      return;
    }
    const score = cosine(vectors.average(a), vectors.average(b));
    $("score").textContent = score.toFixed(2);
    $("verdict").textContent = score > 0.7 ? "Closely related" : score > 0.4 ? "Somewhat related" : "Mostly unrelated";
    const head = b.map((w) => `<th scope="col">${esc(w)}</th>`).join("");
    const rows = a
      .map((w) => {
        const cells = b
          .map((v) => {
            const s = cosine(vectors.get(w), vectors.get(v));
            const mix = Math.round(Math.max(0, s) * 55);
            return `<td style="background:color-mix(in srgb, var(--dot) ${mix}%, var(--bg))">${s.toFixed(2)}</td>`;
          })
          .join("");
        return `<tr><th scope="row">${esc(w)}</th>${cells}</tr>`;
      })
      .join("");
    $("grid").innerHTML = `<tr><td></td>${head}</tr>${rows}`;
    $("used").textContent =
      "The large score compares the average vector of each text. The grid compares word with word. Related means a shared topic, not agreement.";
  }

  // ---------- Wiring ----------

  const save = () => {
    try {
      localStorage.setItem("embedding-visualizer", JSON.stringify([$("text").value, $("a").value, $("b").value]));
    } catch {}
  };

  function update() {
    const text = $("text").value;
    tokens = tokenizer.encode(text);
    // Start on the token whose word takes the most merging: it shows the most.
    selected = tokens.reduce((best, t, i) => (t.chunk.length > tokens[best].chunk.length ? i : best), 0);
    words = [...new Set(vectors.useful(text))].slice(0, MAX_WORDS);
    $("focus").innerHTML = words.map((w) => `<option>${esc(w)}</option>`).join("");
    focus = words.includes(focus) ? focus : words[0] || "";
    $("focus").value = focus;
    drawTokens();
    drawMerges();
    drawStrips();
    drawMap();
    drawNear();
    save();
  }

  let timer;
  $("text").addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(update, 120);
  });
  $("tokens").addEventListener("click", (e) => {
    const button = e.target.closest(".token");
    if (!button) return;
    selected = +button.dataset.i;
    for (const t of $("tokens").children) t.setAttribute("aria-pressed", t === button);
    drawMerges();
  });
  for (const id of ["show-text", "show-ids"])
    $(id).addEventListener("click", () => {
      showIds = id === "show-ids";
      $("show-ids").setAttribute("aria-pressed", showIds);
      $("show-text").setAttribute("aria-pressed", !showIds);
      drawTokens();
    });
  $("strips").addEventListener("pointerover", (e) => {
    const cells = e.target.parentElement;
    if (!cells?.classList.contains("cells")) return;
    const i = [...cells.children].indexOf(e.target);
    const word = cells.parentElement.dataset.word;
    $("cell").textContent = `${word}, number ${i + 1} of ${vectors.dims}: ${vectors.get(word)[i].toFixed(3)}`;
  });
  $("map").addEventListener("click", (e) => e.target.dataset.word && setFocus(e.target.dataset.word));
  $("focus").addEventListener("change", () => setFocus($("focus").value));
  for (const id of ["a", "b"]) $(id).addEventListener("input", () => { drawCompare(); save(); });

  const buttons = (id, items, pick) => {
    for (const [name, value] of Object.entries(items)) {
      const button = document.createElement("button");
      button.textContent = name;
      button.addEventListener("click", () => pick(value));
      $(id).append(button);
    }
  };
  buttons("examples", EXAMPLES, (text) => { $("text").value = text; update(); });
  buttons("pairs", PAIRS, ([a, b]) => { $("a").value = a; $("b").value = b; drawCompare(); save(); });

  try {
    const saved = JSON.parse(localStorage.getItem("embedding-visualizer"));
    if (saved) ["text", "a", "b"].forEach((id, i) => { if (typeof saved[i] === "string") $(id).value = saved[i]; });
  } catch {}
  update();
  drawCompare();
  let width = $("map").clientWidth;
  new ResizeObserver(() => {
    if ($("map").clientWidth !== width) {
      width = $("map").clientWidth;
      drawMap();
    }
  }).observe($("map"));
}
