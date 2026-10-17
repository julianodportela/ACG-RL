# Working together

Use a short branch per change, open a pull request, and ask a teammate to review it.
Describe the behavior changed and how it was checked. The repository starts without
a chosen software license; agree on one together before external redistribution.

```bash
git switch -c feature/descriptive-name
python -m pip install -e '.[dev]'
ruff format .
ruff check .
pytest -q
```

With uv, use `uv sync --extra dev --locked` and prefix commands with `uv run` to
reproduce the locked environment. Model/training extras are optional and substantially
larger. Review lockfile updates whenever dependency ranges change.

Keep the CPU core independent of torch/TRL. Import heavy dependencies inside the
relevant model/training entrypoints. Test verifier behavior and scientific invariants
(e.g. split leakage and selector signal provenance) when changing those components.
CI checks CPU functionality; a GPU smoke run is required before claiming that a training
change works.

For experiments, record the git commit, configuration, seeds, model revision, decoding
settings, dataset manifest, hardware, package versions, and token/rollout accounting.
Commit changes before a research run so its code revision is identifiable. Store run
outputs outside git; attach concise results to the PR or an agreed shared artifact store.
Never commit credentials, model caches, or private access tokens.

The uploaded proposal is background material. Its research plans and AI-use statement
have not been converted into repository automation or agent instructions. Follow your
course's actual rules when preparing assessed writing.
