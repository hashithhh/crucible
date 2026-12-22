import { Tokenizer } from "./tokenizer.mjs";

const el = id => document.getElementById(id);
const show = (id, value) => el(id).textContent = value;
const visible = text => text.replaceAll(" ", "·").replaceAll("\n", "↵")
  .replaceAll("\t", "⇥").replaceAll("\r", "␍");

function playground(tok) {
  const input = el("input"), word = el("word");
  const decoder = new TextDecoder("utf-8", {fatal: true, ignoreBOM: true});
  const names = tok.bytes.map(bytes => {
    try {
      return visible(decoder.decode(Uint8Array.from(bytes)));
    } catch {
      return bytes.map(b => "0x" + b.toString(16).toUpperCase()).join(" ");
    }
  });
  show("marker", [...tok.specials.keys()].join(", "));

  function strip(target, ids, next) {
    const fragment = document.createDocumentFragment();
    let second = -1;
    for (const [i, id] of ids.entries()) {
      const item = document.createElement("span");
      const label = document.createElement("small");
      item.textContent = names[id];
      label.textContent = id;
      if (i !== second && next && id === next.a && ids[i + 1] === next.b) {
        second = i + 1;
      }
      if (i <= second) item.className = "active";
      item.append(label);
      fragment.append(item);
    }
    el(target).replaceChildren(fragment);
  }

  let chunks, frames, index;
  function render() {
    const frame = frames[index], next = frames[index + 1];
    strip("pieces", frame?.ids ?? [], next);
    show("progress", frame ? `Step ${index} of ${frames.length - 1}` : "");
    el("prev").disabled = !index;
    el("next").disabled = !next;
    if (next) {
      show("detail", `Next pair “${names[next.a]}” + “${names[next.b]}” forms “${names[next.rank]}” (ID ${next.rank}).`);
    } else {
      show("detail", !frame ? "Type text to begin." : chunks[word.value].special
        ? "The special token stays whole." : "No more pairs can merge.");
    }
  }

  function choose() {
    const chunk = chunks[word.value];
    frames = !chunk ? [] : chunk.special ? [chunk] : [...tok.steps(chunk.text)];
    index = 0;
    render();
  }

  function update() {
    const previous = chunks?.[word.value]?.text;
    chunks = [...tok.chunks(input.value, el("allow").checked ? "all" : [])];
    const ids = chunks.flatMap(chunk => chunk.ids);
    const bytes = new TextEncoder().encode(input.value).length;
    show("count", `${ids.length} token${ids.length === 1 ? "" : "s"} · ${bytes} byte${bytes === 1 ? "" : "s"}`);
    strip("tokens", ids);
    word.replaceChildren();
    word.disabled = !chunks.length;
    chunks.forEach(({text}, i) => word.add(new Option(visible(text), i)));
    const match = chunks.findIndex(c => c.text === previous);
    const firstMerge = chunks.findIndex(c => !c.special && c.ids.some(id => id >= 256));
    word.selectedIndex = match >= 0 ? match : Math.max(0, firstMerge);
    choose();
  }

  input.oninput = el("allow").onchange = update;
  word.onchange = choose;
  el("prev").onclick = () => { index--; render(); };
  el("next").onclick = () => { index++; render(); };
  update();
}

function stories(samples) {
  const picker = el("story");
  samples.forEach(({n}, i) => picker.add(new Option(`Story ${n} of ${samples.length}`, i)));
  picker.onchange = () => {
    const sample = samples[picker.value];
    show("prompt", sample.prompt);
    show("continuation", sample.continuation);
  };
  picker.onchange();
}

function row(table, ...values) {
  const tr = el(table).insertRow();
  for (const value of values) tr.insertCell().textContent = value;
}

function experiments({runs, points, caveat}) {
  const labels = {
    baseline: "Baseline", "lr_2e-4": "Lower learning rate", no_warmup: "No warmup",
    moe4: "Mixture of experts", hybrid128: "Hybrid attention",
  };
  const picker = el("variant"), base = runs[0];
  show("limits", `The mixture of experts had the lowest held-out loss after ${base.steps} steps. These short runs only show how quickly each setup learned early on.`);
  runs.forEach(({name, loss}, i) => {
    row("runs", labels[name], loss.toFixed(4));
    if (i) picker.add(new Option(labels[name], i, false, name === "moe4"));
  });

  const plot = el("plot");
  const losses = runs.flatMap(r => r.curve.map(([, y]) => y));
  const low = Math.min(...losses), high = Math.max(...losses);
  const last = base.curve.at(-1)[0];
  const x = step => 42 + 294 * step / last;
  const y = loss => 14 + 135 * (high - loss) / (high - low);
  function draw(type, attrs, label = "") {
    const node = document.createElementNS(plot.namespaceURI, type);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    node.textContent = label;
    plot.append(node);
  }
  picker.onchange = () => {
    const run = runs[picker.value];
    plot.replaceChildren();
    for (const loss of [high, (high + low) / 2, low]) {
      draw("line", {x1: x(0), x2: x(last), y1: y(loss), y2: y(loss)});
      draw("text", {x: 0, y: y(loss) + 4}, loss.toFixed(2));
    }
    for (const step of [base.curve[0][0], last]) {
      draw("text", {x: x(step), y: 174, "text-anchor": "middle"}, step);
    }
    draw("text", {x: 152, y: 174}, "Training step");
    for (const series of [base, run]) {
      draw("polyline", {class: series.name,
        points: series.curve.map(([s,l]) => x(s) + "," + y(l)).join(" ")});
    }
    show("legend", `${labels[run.name]} (solid) ends at ${run.curve.at(-1)[1].toFixed(4)}. The baseline (dashed) ends at ${base.curve.at(-1)[1].toFixed(4)}. Loss is in nats per token.`);
  };
  picker.onchange();
  const [count, parameters] = caveat.match(/\d+/g);
  show("caveat", `The curve is uncertain because the study fitted ${parameters} parameters to just ${count} points.`);
  const millions = points.at(-1).params / 1_000_000;
  show("size", ` with ${millions.toFixed(1)} million parameters`);
  for (const p of points) {
    row("sizes", p.size, p.params.toLocaleString("en-US"), p.tokens_per_param, p.val_loss.toFixed(4));
  }
}

async function load(name) {
  const response = await fetch("./data/" + name);
  if (!response.ok) throw new Error(name);
  return response.text();
}

try {
  const [model, json] = await Promise.all([load("tinystories-2048.model"), load("study.json")]);
  const data = JSON.parse(json);
  playground(new Tokenizer(model, data.categories));
  stories(data.samples);
  experiments(data);
  el("status").hidden = true;
  document.querySelector("main").hidden = false;
} catch (error) {
  console.error(error);
  show("status", "Could not load the site data. Please reload the page.");
}
