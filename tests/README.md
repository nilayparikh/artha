# Tests

```text
tests/
├── contracts/     # backend-agnostic storage contract suites
├── unit/          # Offline, fast tests (no network, no external services)
├── integration/   # Env-gated live gateway smoke + skipped-if-absent reference-bundle regression
└── fixtures/      # Synthetic DoclingDocument JSON and other small fixtures (tracked)
```

## Conventions

- Unit tests must stay fully offline: use Chroma `EphemeralClient`, in-memory NetworkX,
  SQLite `:memory:`, `httpx.MockTransport`, and fake embedding responses.
- Mark tests that need external services with `@pytest.mark.integration` (and
  `@pytest.mark.live` when they call the configured gateway directly).
- Real/source PDFs are **not** stored here; put them in `data/examples/` (git-ignored).
- Run everything with: `.\.venv\Scripts\python.exe -m pytest`
- Run only offline unit tests: `.\.venv\Scripts\python.exe -m pytest tests/unit`
