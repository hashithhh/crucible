import json
import random
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest

from tokenizer import Tokenizer, pretokenize

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"


def test_static_data_current():
    expected = runpy.run_path(str(SITE / "build.py"))["assets"]()
    actual = {p.name: p.read_bytes() for p in (SITE / "data").iterdir()}
    assert actual == expected, "Run python site/build.py"


def examples():
    stories = json.loads((ROOT / "results/c4_samples.json").read_bytes())
    for sample in stories["samples"]:
        yield sample["prompt"] + sample["continuation"]
    parts = [
        "",
        "I'd",
        "we'LL",
        "they're",
        "it'ſ",
        "can't",
        "you'Ve",
        "I’m",
        "123456789",
        "٣४２²",
        "\t   \r\n  ",
        "\x85\u00a0\u200a",
        "\ufeff",
        "👩🏽‍💻",
        "🇮🇳",
        "cafe\u0301",
        "a\u0303\u0308",
        "తెలుగు",
        "서울",
        "中文",
        "مرحبا",
        "हिन्दी",
        "hello",
        " the",
        "aaaaaa",
        "<|endoftext|>",
        "\x00",
        "!!!\n",
        "  \n \r  ",
        "🐈cat",
        "<script>",
        " " * 100,
    ]
    yield from parts
    rng = random.Random(459)
    for _ in range(600):
        pieces = rng.choices(parts, k=rng.randrange(4, 30))
        for _ in range(6):
            cp = rng.randrange(0x110000)
            if not 0xD800 <= cp <= 0xDFFF:
                pieces.insert(rng.randrange(len(pieces)), chr(cp))
        yield "".join(pieces)


@pytest.mark.skipif(not shutil.which("node"), reason="Node is missing")
def test_browser_encoder():
    tok = Tokenizer()
    tok.load(str(ROOT / "models/tinystories-2048"))
    texts = list(examples())
    assert len(set(texts)) >= 500
    script = r"""
    import fs from 'node:fs';
    import assert from 'node:assert/strict';
    import {Tokenizer} from './tokenizer.mjs';
    const read = path => fs.readFileSync(path, 'utf8');
    const tok = new Tokenizer(read('data/tinystories-2048.model'),
                              JSON.parse(read('data/study.json')).categories);
    assert.throws(() => tok.encode('', ['unknown']));
    assert.throws(() => tok.encode('', '<|endoftext|>'));
    for (const text of JSON.parse(read(0))) {
      const parts = [...tok.chunks(text)].map(chunk => chunk.text);
      const all = tok.encode(text, 'all');
      assert.deepEqual(all, tok.encode(text, [...tok.specials.keys()]));
      console.log(JSON.stringify([parts, tok.encode(text), all]));
    }
    """
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=SITE,
        check=True,
        input=json.dumps(texts).encode(),
        stdout=subprocess.PIPE,
    )
    for text, row in zip(texts, result.stdout.splitlines(), strict=True):
        parts, ordinary, special = json.loads(row)
        assert parts == pretokenize(text)
        assert ordinary == tok.encode(text)
        assert special == tok.encode(text, allowed_special="all")
