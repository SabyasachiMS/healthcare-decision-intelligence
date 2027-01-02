import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "export_summary.py"


def run_export(tmp_path, data, *args):
    source = tmp_path / "sample summary.csv"
    source.write_bytes(data.encode("utf-8"))
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(source), *args], capture_output=True
    )


@pytest.mark.parametrize("fmt", ["csv", "json"])
def test_export_preserves_values_and_order(tmp_path, fmt):
    data = '\ufeffid,label,score\r\n001,"café, A",1.2300\r\n002,"two\nlines",'
    result = run_export(tmp_path, data, "--format", fmt)
    assert result.returncode == 0, result.stderr
    text = result.stdout.decode("utf-8")
    if fmt == "json":
        rows = json.loads(text)
    else:
        rows = list(csv.DictReader(io.StringIO(text, newline="")))
    assert list(rows[0]) == ["id", "label", "score"]
    assert rows == [
        {"id": "001", "label": "café, A", "score": "1.2300"},
        {"id": "002", "label": "two\nlines", "score": ""},
    ]


@pytest.mark.parametrize(
    "data,args,error",
    [
        ("a,b\n", [], "--format"),
        ("a,b\n", ["--format", "xml"], "invalid choice"),
        ("a,a\n1,2", ["--format", "json"], "duplicate"),
        ("a,b\n1,2\n3", ["--format", "csv"], "line 3"),
        ("a,b\n1,2,3", ["--format", "json"], "line 2"),
        ("", ["--format", "csv"], "header"),
    ],
)
def test_invalid_input_produces_no_partial_output(tmp_path, data, args, error):
    result = run_export(tmp_path, data, *args)
    assert result.returncode == 2
    assert error in result.stderr.decode()
    assert not result.stdout
