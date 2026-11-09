# Contributing

## Development workflow

Use a short branch for a coherent change and have a teammate review the pull request.

```bash
git switch -c codex/descriptive-name
uv sync --locked --extra dev
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest -q
```

Keep the generator, verifier, selectors and controller state machine testable without model
downloads. Import heavy dependencies inside model/training entrypoints. Tests should cover
scientific invariants such as exact scoring, split isolation, attribution, protocol identity,
optimizer continuity and cost accounting. CPU tests and mocks do not establish GPU correctness.

## Project documentation

- Keep the [README](README.md) concise: purpose, implemented status, headline evidence and navigation.
- Update [status](docs/status.md) when capabilities or accepted result records change.
- Update [method](docs/experiments.md) for implemented algorithm/data-policy changes and
  [running](docs/running.md) for entrypoint changes.
- Track proposed work in [the roadmap](docs/roadmap.md), with a clear completion criterion.
- Label old plans, partial results and completed records. Preserve dated measurements and
  provenance; add an explicit correction rather than silently rewriting historical outcomes.
- Distinguish source-verified features, locally verified checks, recorded GPU outcomes and
  planned experiments. Do not turn a job reference or a prose summary into a verified result.
- Check relevant remote branches as well as main before concluding an implementation is absent.
  Record which commit was inspected. Experiments developed on another branch need a clear index.
- Keep links relative within repository Markdown and use exact script names/available flags.

## Experiments and artifacts

Record source commit/dirty state, configuration, seeds, model/base/adapter identities,
tokenizer/prompt, decoding, data manifests, execution settings, hardware and package versions.
Keep generated, optimizer-consumed and evaluation costs separate. Match actual cost when
claiming equal-budget performance. Preserve failed attempts and negative findings.

Commit accepted experiment code before running it. Verify a training change on the actual GPU
path before claiming it works. Starting a GPU run, changing a frozen protocol, and publishing
a result are separate actions from editing documentation.

Keep final-test model evaluation outside tuning/selector feedback. Validating test manifests
and excluding their IDs is allowed by the current controller design; using test scores to
guide selection is not.

Store bulk outputs and checkpoint binaries outside Git. Commit manageable reports and
checksummed shareable artifacts, and document what is still unavailable. Do not commit
credentials, model caches or private tokens. Automatic adaptive-run resume is currently
unsupported; any implementation must restore all training/controller/RNG/cost state together.

The repository has no chosen software license; agree on one before external redistribution.
The proposal is background material, not repository automation instructions. Follow the
course's actual requirements when preparing assessed writing.
