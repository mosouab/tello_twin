"""manifest.csv, README.md, splits.yaml and the command line (spec 9.1, 9.3)."""
import csv
import json
from pathlib import Path

import pytest
import yaml

from tello_dataset.catalog import MANIFEST_FIELDS, write_card, write_manifest, write_splits
from tello_dataset.cli import main

RAW = Path(__file__).parent / "data" / "fixture" / "raw"
FLIGHT = RAW / "fixture" / "fixture_01_ident_short"


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    """The fixture built once, plus four copies of its quality file under other ids (one passing)."""
    out = tmp_path_factory.mktemp("processed")
    assert main(["build", str(FLIGHT), "--out", str(out)]) == 0
    q = json.loads((out / "fixture_01_ident_short.quality.json").read_text())
    for i in range(2, 6):
        qi = dict(q, flight_id=f"fixture_{i:02d}_ident_short", passed=(i == 2))
        (out / f"{qi['flight_id']}.quality.json").write_text(json.dumps(qi))
    return out


def test_manifest_has_one_row_per_flight(processed):
    path = write_manifest(processed)
    rows = list(csv.DictReader(path.open()))
    assert [r["flight_id"] for r in rows] == [f"fixture_{i:02d}_ident_short" for i in range(1, 6)]
    assert list(rows[0]) == MANIFEST_FIELDS
    assert rows[0]["source"] == "fake" and rows[0]["failed_checks"] == "vicon_loss"
    assert rows[0]["plan"] == "ident_short" and float(rows[0]["delay_x"]) == pytest.approx(0.6, abs=0.06)


def test_card_lists_flights_and_columns(processed):
    text = write_card(processed).read_text()
    assert "5 flights (1 pass" in text and "| `velh_x` |" in text and "Known limitations" in text


def test_splits_are_by_flight_fixed_and_seeded(processed):
    path = write_splits(processed, seed=3, val=0.2, test=0.2)
    s = yaml.safe_load(path.read_text())
    ids = s["train"] + s["val"] + s["test"]
    assert sorted(ids) == [f"fixture_{i:02d}_ident_short" for i in range(1, 6)] and len(s["test"]) == 1
    with pytest.raises(FileExistsError):
        write_splits(processed, seed=3)
    again = yaml.safe_load(write_splits(processed, seed=3, val=0.2, test=0.2, force=True).read_text())
    assert again == s
    only = yaml.safe_load(write_splits(processed, passed_only=True, force=True).read_text())
    assert only["train"] + only["val"] + only["test"] == ["fixture_02_ident_short"]
    with pytest.raises(ValueError):
        write_splits(processed, val=0.6, test=0.5, force=True)


def test_cli_build_all_manifest_split(tmp_path, capsys):
    out = tmp_path / "v1.0"
    assert main(["build-all", str(RAW), "--out", str(out)]) == 0
    assert "1 of 1 flights built" in capsys.readouterr().out
    assert main(["manifest", str(out)]) == 0
    assert (out / "manifest.csv").exists() and (out / "README.md").exists()
    assert main(["split", str(out), "--seed", "1"]) == 0
    assert main(["split", str(out)]) == 1                          # splits are fixed once written
    assert main(["build-all", str(tmp_path / "nothing"), "--out", str(out)]) == 1
    assert main(["build", str(tmp_path), "--out", str(out)]) == 1
    assert "error:" in capsys.readouterr().err
