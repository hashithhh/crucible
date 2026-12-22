const utf8 = new TextEncoder();

function pattern({ L, N }) {
  const S = "\t\n\v\f\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000";
  // Keep case folding local to contractions. Python also folds long s.
  return new RegExp([
    "'(?:[sSſdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])",
    `[^\\r\\n${L}${N}]?[${L}]+`,
    `[${N}]{1,3}`,
    ` ?[^${S}${L}${N}]+[\\r\\n]*`,
    `[${S}]+$`,
    `[${S}]*[\\r\\n]`,
    `[${S}]+(?![^${S}])`,
    `[${S}]`,
  ].join("|"), "gu");
}

export class Tokenizer {
  constructor(model, categories) {
    this.pattern = pattern(categories);
    const [header, type, count, ...lines] = model.trimEnd().split(/\r?\n/);
    if (header !== "crucible-bpe v2" || type !== "pattern cl100k") {
      throw new Error("Unexpected model format");
    }
    this.bytes = Array.from({length: 256}, (_, i) => [i]);
    this.pairs = new Map();
    this.specials = new Map();
    const n = Number(count.split(" ")[1]);
    for (const line of lines.slice(0, n)) {
      const [a, b] = line.split(" ").map(Number);
      if (!this.pairs.has(a)) this.pairs.set(a, new Map());
      this.pairs.get(a).set(b, this.bytes.length);
      this.bytes.push([...this.bytes[a], ...this.bytes[b]]);
    }
    for (const line of lines.slice(n + 1)) {
      const split = line.indexOf(" ");
      const id = Number(line.slice(0, split));
      const literal = JSON.parse(line.slice(split + 1));
      this.specials.set(literal, id);
      this.bytes[id] = [...utf8.encode(literal)];
    }
  }

  *steps(text) {
    let ids = [...utf8.encode(text)];
    yield {ids};
    while (ids.length > 1) {
      let rank = Infinity;
      let a, b;
      for (let i = 1; i < ids.length; i++) {
        const candidate = this.pairs.get(ids[i-1])?.get(ids[i]);
        if (candidate < rank) {
          rank = candidate;
          [a, b] = [ids[i-1], ids[i]];
        }
      }
      if (rank === Infinity) return;
      const next = [];
      for (let i = 0; i < ids.length; i++) {
        if (ids[i] === a && ids[i+1] === b) {
          next.push(rank);
          i++;
        } else next.push(ids[i]);
      }
      ids = next;
      yield {ids, rank, a, b};
    }
  }

  *ordinary(text) {
    for (const part of text.match(this.pattern) ?? []) {
      let ids;
      for (const state of this.steps(part)) ids = state.ids;
      yield {text: part, ids};
    }
  }

  *chunks(text, allowed = []) {
    if (allowed === "all") allowed = this.specials.keys();
    if (typeof allowed === "string") throw new Error("Expected a collection or all");
    const names = [...allowed].sort((a,b) => b.length - a.length);
    for (const name of names) {
      if (!this.specials.has(name)) throw new Error("Unknown special token");
    }
    let start = 0;
    if (names.length) {
      const regex = new RegExp(names.map(s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|"), "gu");
      for (const match of text.matchAll(regex)) {
        yield* this.ordinary(text.slice(start, match.index));
        yield {text: match[0], ids: [this.specials.get(match[0])], special: true};
        start = match.index + match[0].length;
      }
    }
    yield* this.ordinary(text.slice(start));
  }

  encode(text, allowed) {
    return [...this.chunks(text, allowed)].flatMap(chunk => chunk.ids);
  }
}
