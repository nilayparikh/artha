# Test fixtures

Tracked, synthetic fixtures used by offline tests live here:

- `docling_sections.json` — raw `DoclingDocument` v1.12.0 payload: shuffled `body.children`
  reading order (a `group` + direct refs + duplicate refs + a `pictures` ref), run-in section
  headings (`Title. N. (1)`) incl. a `code`-mislabeled block, embedded running furniture
  (`Direct Taxes Committee`, `[Sec 1-3]`, `CH. I`, running title), standalone page number,
  a caption text block, and a multi-page comparative mapping table pair (banner + header rows,
  blank-cell continuation rows with orphan carry-over cells on the next page), `pages` dict.
- `docling_wrapped.json` — docling-serve-style wrapper: `json_content` as a JSON **string**
  plus `md_content`.
- `markdown_only.md` — Markdown fallback: ATX headings, pipe table, `![Image](...)` ref.
- `metadata.json` — statute manifest with an unknown key (`custom_field`) that the loader
  stores in `BundleMetadata.extra`.

Do not commit real statutory compendium PDFs or extracted full-text dumps here.
Place real source bundles in `data/examples/` instead (git-ignored); the
`tests/integration/test_reference_bundle.py` regression skips when they are absent.
