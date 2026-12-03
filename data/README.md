# Data

Put the annual reports (PDF) in `data/raw/`, named `<company>_<year>.pdf`, for example
`totalenergies_2025.pdf`, `air_liquide_2025.pdf` or `LVMH_2025.pdf`. The file name gives the
company name and the year shown in citations.

French listed companies publish their *Document d'enregistrement universel* (URD) on their
investor-relations website, and on the AMF database. Download them yourself: the PDFs are
not redistributed in this repository (`data/raw/` is git-ignored).

Then build the index:

```bash
uv run finrag ingest            # BM25 only
uv run finrag ingest --dense    # hybrid: needs `uv sync --extra dense`, downloads an embedding model
```

No real report at hand? `uv run python scripts/make_example_report.py` writes the fictional
report used by the tests.

## Corpus used for the results

Five 2025 *Documents d'enregistrement universels* (French), downloaded from each company's
official investor website (December 2026). About 3,100 pages and 14,000 chunks; indexing
takes about one minute on a laptop.

| File | Source | Size |
|---|---|---|
| `TotalEnergies_2025.pdf` | https://totalenergies.com/system/files/documents/totalenergies_document-enregistrement-universel-2025_2026_fr.pdf | 21.9 MB |
| `LVMH_2025.pdf` | https://lvmh-com.cdn.prismic.io/lvmh-com/aczoaJGXnQHGZKQt_Documentd%27enregistrementuniversel2025.pdf | 9.8 MB |
| `Air_Liquide_2025.pdf` | https://www.airliquide.com/sites/airliquide.com/files/2026-03/air-liquide-document-enregistrement-universel-interactif-2025.pdf | 59.5 MB |
| `BNP_Paribas_2025.pdf` | https://invest.bnpparibas/document/document-d-enregistrement-universel-et-rapport-financier-annuel-2025-pdf | 12.9 MB |
| `AXA_2025.pdf` | https://www-axa-com.cdn.prismic.io/www-axa-com/aeigksBOoF08xM_c_axa_urd2025_accessibleb_vf.pdf | 16.1 MB |
