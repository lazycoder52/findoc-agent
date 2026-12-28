"""Curated real public Indian corporate financial PDF corpus & downloader."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import httpx
import pymupdf

from findoc.ingest.models import CorpusDocument

DEFAULT_RAW_DIR = Path("data/raw")
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

DEFAULT_CORPUS: tuple[CorpusDocument, ...] = (
    CorpusDocument(
        doc_id="infosys_fy25_annual_report",
        company="Infosys",
        fiscal_year="FY25",
        doc_type="annual_report",
        filename="infosys_fy25_annual_report.pdf",
        url=(
            "https://nsearchives.nseindia.com/corporate/"
            "Infosys_02062025154237_infosys-ar-2025.pdf"
        ),
    ),
    CorpusDocument(
        doc_id="wipro_fy25_press_release",
        company="Wipro",
        fiscal_year="FY25",
        doc_type="quarterly_result",
        filename="wipro_fy25_press_release.pdf",
        url=(
            "https://www.wipro.com/content/dam/nexus/en/investor/quarterly-results/"
            "2024-2025/q4fy25/press-release-q4fy25.pdf"
        ),
    ),
    CorpusDocument(
        doc_id="wipro_fy25_datasheet",
        company="Wipro",
        fiscal_year="FY25",
        doc_type="fact_sheet",
        filename="wipro_fy25_datasheet.pdf",
        url=(
            "https://www.wipro.com/content/dam/nexus/en/investor/quarterly-results/"
            "2024-2025/q4fy25/datasheet-q4fy25.pdf"
        ),
    ),
    CorpusDocument(
        doc_id="hcltech_fy25_audited_results",
        company="HCLTech",
        fiscal_year="FY25",
        doc_type="financial_statements",
        filename="hcltech_fy25_audited_results.pdf",
        url=(
            "https://www.hcltech.com/sites/default/files/documents/investor-reports/"
            "Audited-Financial-Results-for-the-quarter-and-year-ended-March-31-2025.pdf"
        ),
    ),
    CorpusDocument(
        doc_id="ril_fy25_consolidated_fs",
        company="Reliance Industries",
        fiscal_year="FY25",
        doc_type="financial_statements",
        filename="ril_fy25_consolidated_fs.pdf",
        url="https://www.ril.com/ar2024-25/pdf/Consolidated-Financial-Statements.pdf",
    ),
    CorpusDocument(
        doc_id="ril_fy25_analyst_pres",
        company="Reliance Industries",
        fiscal_year="FY25",
        doc_type="investor_presentation",
        filename="ril_fy25_analyst_pres.pdf",
        url=(
            "https://www.ril.com/sites/default/files/2025-04/"
            "RIL_4Q_FY25_Analyst_Presentation_25Apr25.pdf"
        ),
    ),
    CorpusDocument(
        doc_id="hdfc_fy25_earnings_pres",
        company="HDFC Bank",
        fiscal_year="FY25",
        doc_type="investor_presentation",
        filename="hdfc_fy25_earnings_pres.pdf",
        url=(
            "https://www.hdfc.bank.in/content/dam/hdfcbankpws/in/en/pdf/financial-results/"
            "2024-2025/quarter-4/q4fy25-earnings-presentation.pdf"
        ),
    ),
    CorpusDocument(
        doc_id="icici_fy25_investor_pres",
        company="ICICI Bank",
        fiscal_year="FY25",
        doc_type="investor_presentation",
        filename="icici_fy25_investor_pres.pdf",
        url=(
            "https://www.icici.bank.in/content/dam/icicibank/india/managed-assets/docs/"
            "about-us/2025/2025-04-Q4-2025-investor-presentation.pdf"
        ),
    ),
)


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a local file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def is_valid_pdf(path: Path) -> bool:
    """Return True if path exists, is non-empty, and starts with PDF magic bytes."""
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    with path.open("rb") as fh:
        return fh.read(5) == b"%PDF-"


def download_corpus(
    raw_dir: Path = DEFAULT_RAW_DIR,
    corpus: Sequence[CorpusDocument] = DEFAULT_CORPUS,
    *,
    force: bool = False,
    timeout: float = 60.0,
) -> list[tuple[CorpusDocument, Path]]:
    """Download public corporate financial PDFs atomically into `raw_dir`."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[tuple[CorpusDocument, Path]] = []

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/pdf,*/*;q=0.8",
    }
    with httpx.Client(follow_redirects=True, timeout=timeout, headers=headers) as client:
        for doc in corpus:
            dest = raw_dir / doc.filename
            if not force and is_valid_pdf(dest):
                downloaded.append((doc, dest))
                continue

            part = dest.with_suffix(dest.suffix + ".part")
            try:
                with client.stream("GET", doc.url) as response:
                    response.raise_for_status()
                    with part.open("wb") as fh:
                        for chunk in response.iter_bytes(chunk_size=65536):
                            fh.write(chunk)
                if not is_valid_pdf(part):
                    raise ValueError(
                        f"Downloaded file for {doc.doc_id} from {doc.url} is not a valid PDF."
                    )
                part.replace(dest)
                downloaded.append((doc, dest))
            except Exception:
                if part.exists():
                    part.unlink(missing_ok=True)
                raise

    return downloaded


def _summarize_corpus(items: Sequence[tuple[CorpusDocument, Path]]) -> dict[str, object]:
    entries: list[dict[str, object]] = []
    total_pages = 0
    total_bytes = 0
    for doc, path in items:
        size = path.stat().st_size
        with pymupdf.open(path) as pdf:
            pages = len(pdf)
        total_pages += pages
        total_bytes += size
        entries.append(
            {
                "doc_id": doc.doc_id,
                "company": doc.company,
                "fiscal_year": doc.fiscal_year,
                "doc_type": doc.doc_type,
                "filename": doc.filename,
                "pages": pages,
                "size_mb": round(size / (1024 * 1024), 2),
                "sha256": compute_sha256(path)[:12],
            }
        )
    return {
        "documents": len(entries),
        "total_pages": total_pages,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "files": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage FinDoc-Agent public PDF corpus.")
    parser.add_argument("--download", action="store_true", help="Download missing corpus PDFs.")
    parser.add_argument("--force", action="store_true", help="Re-download existing PDFs.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    args = parser.parse_args()

    if args.download or args.force:
        items = download_corpus(raw_dir=args.raw_dir, force=args.force)
    else:
        items = [
            (doc, args.raw_dir / doc.filename)
            for doc in DEFAULT_CORPUS
            if is_valid_pdf(args.raw_dir / doc.filename)
        ]

    print(json.dumps(_summarize_corpus(items), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
