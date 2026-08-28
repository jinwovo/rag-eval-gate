# Releasing

## Publishing to PyPI (one-time setup, then one command per release)

`rag-eval-gate` on PyPI belongs to an unrelated project in the same space, so this
publishes as **`retrieval-eval-gate`**. The import package, the GitHub repository and the
console script keep the shorter name. Two steps make `pip install retrieval-eval-gate`
work.

**1. Register Trusted Publishing** at
<https://pypi.org/manage/account/publishing/> — no API token is created or stored anywhere:

| field | value |
|---|---|
| PyPI project name | `retrieval-eval-gate` |
| Owner | `jinwovo` |
| Repository | `rag-eval-gate` |
| Workflow name | `release.yml` |
| Environment | `pypi` |

Then create the `pypi` environment under repository *Settings → Environments*. It needs no
secrets; the workflow authenticates with a short-lived OIDC token.

**2. Tag.**

```bash
# bump src/rag_eval_gate/version.py first — the workflow fails if the tag disagrees with it
git tag v0.1.0 && git push origin v0.1.0
```

`release.yml` builds, checks the tag against the packaged version, installs the wheel and
runs the CLI before publishing. The README already advertises `pip install retrieval-eval-gate`, so nothing changes
afterwards.

## GitHub Pages

`pages.yml` deploys `docs/` on every push that touches it, after running
`docs/audit-math.test.mjs` — the page's arithmetic is checked against the Python
implementation before it goes anywhere. Enable it once at *Settings → Pages → Source:
GitHub Actions*.

## Version

`src/rag_eval_gate/version.py` is the single source; `pyproject.toml` reads it. Bump it in
the same commit as the change it describes, not at tag time.
