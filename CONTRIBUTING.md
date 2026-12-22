# Contributing to Crucible

- Keep `tokenizer.py` standard-library only. Use pytest and Hypothesis only in tests.
  Test the tokenizer through its public interface, including training, encoding,
  decoding, special tokens and persistence.
- Document each new constant and its rationale in an
  [architecture decision record](docs/adr/TEMPLATE.md). Amend dated decisions
  when evidence changes.
- Before running a new check, commit its procedure, threshold, rationale and
  response to failure in the [results ledger](results/LEDGER.md). Label any
  retrospective entry as a backfill.
- Run the [CPU tests](README.md#quick-start-on-linux) and report any skips.

Crucible uses the [Apache License 2.0](LICENSE).
