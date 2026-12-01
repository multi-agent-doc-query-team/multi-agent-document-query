"""Reproducible deterministic parser benchmark for the bundled fixtures."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from app.ingestion.registry import registry


FIXTURES = (
    "valid_document.pdf",
    "valid_presentation.pptx",
    "valid_document.docx",
    "valid_document.html",
    "valid_report.xml",
    "valid_table.csv",
    "valid_spreadsheet.xlsx",
    "valid_log.las",
)


def main() -> None:
    fixture_dir = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
    results: list[dict[str, object]] = []

    for name in FIXTURES:
        path = fixture_dir / name
        payload = path.read_bytes()
        durations_ms: list[float] = []
        parsed = None

        for _ in range(5):
            started = time.perf_counter()
            parsed = registry.parse_file(payload, name)
            durations_ms.append((time.perf_counter() - started) * 1000)

        assert parsed is not None
        results.append(
            {
                "file": name,
                "median_parse_ms": round(statistics.median(durations_ms), 3),
                "source_units": len(parsed.source_units),
            }
        )

    medians = [float(item["median_parse_ms"]) for item in results]
    report = {
        "documents": len(results),
        "source_units": sum(int(item["source_units"]) for item in results),
        "mean_document_median_ms": round(statistics.mean(medians), 3),
        "median_document_median_ms": round(statistics.median(medians), 3),
        "results": results,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
