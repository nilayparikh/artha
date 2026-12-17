# Example document bundles

Drop **offline post-Docling processed document bundles** here for Learning. No PDF conversion or
docling-serve is run by this project.

## Recommended bundle layout

```text
data/examples/<bundle-name>/
├── <Document>.json        # required: DoclingDocument JSON (raw or wrapped job result)
├── <Document>.md          # optional: Markdown export (fallback / cross-check)
├── metadata.json          # optional manifest (recommended when naming is ambiguous)
└── artifacts/             # optional page images / pictures (not parsed; provenance only)
```

Existing bundle: `income-tax-act-2025-india/` (ICAI Income Tax Act, 2025 compendium).

## Optional `metadata.json`

```json
{
  "statute_code": "ITA_2025",
  "statute_name": "Income-tax Act, 2025",
  "year": 2025,
  "status": "in_force",
  "effective_from": "2026-04-01",
  "doc_type": "act_compendium",
  "edition": "Second Edition, March 2026",
  "mapping_direction": "new_to_old"
}
```

If omitted, statute code/name/effective date are inferred from the filename, `origin.filename`
and cover/TOC text (CLI `--statute` overrides). Suggested naming for future bundles:
`ITR_2026_compendium/`, `ITA_1961_compendium/`, `ITR_1962_compendium/`.

## Accepted inputs

- Raw DoclingDocument JSON (`schema_name: "DoclingDocument"`, v1.x)
- Docling Serve-style result JSON (`{"document": {"json_content": "...", "md_content": "..."}}`)
- Markdown-only bundle (reduced structure confidence)
- Multiple documents in one bundle

Everything in this folder is git-ignored except this README and `.gitkeep`.
Do not place credentials, API keys, or personal data here.
