"""Export a benchmark summary as UTF-8 CSV or JSON on stdout.

From the repository root, run either command with Python 3.10 or newer.

    python benchmarks/export_summary.py benchmarks/paper01_ranking/results/main_summary.csv --format json
    python benchmarks/export_summary.py benchmarks/paper01_ranking/results/main_summary.csv --format csv

JSON is an array of objects. Values stay strings to preserve precision,
leading zeros and empty cells. Both formats retain the input row order.
"""

import argparse
import csv
import io
import json
import sys
from pathlib import Path


def export_summary(path: Path, output_format: str) -> str:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        header = next(reader, [])
        if not header or any(not name.strip() for name in header):
            raise ValueError("expected a non-empty header for each column")
        if len(set(header)) != len(header):
            raise ValueError("duplicate column names")
        rows = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(
                    f"line {reader.line_num}: expected {len(header)} fields, got {len(row)}"
                )
            rows.append(row)

    if output_format == "json":
        records = [dict(zip(header, row)) for row in rows]
        return json.dumps(records, ensure_ascii=False, indent=2) + "\n"

    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(header)
    writer.writerows(rows)
    return output.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("summary", type=Path, help="benchmark summary CSV file")
    parser.add_argument("--format", choices=("csv", "json"), required=True)
    args = parser.parse_args()
    try:
        result = export_summary(args.summary, args.format)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    sys.stdout.buffer.write(result.encode("utf-8"))


if __name__ == "__main__":
    main()
