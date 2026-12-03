"""Write the fictional test report to data/raw/ to try the app without real data."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from conftest import PAGES, write_pdf  # noqa: E402

out = Path("data/raw")
out.mkdir(parents=True, exist_ok=True)
write_pdf(out / "Exemple_SA_2025.pdf", PAGES)
print(f"Wrote {out / 'Exemple_SA_2025.pdf'} (fictional company)")
