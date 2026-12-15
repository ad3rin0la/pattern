"""Offline checks for the nitrogenase importer and optional cached inputs."""

import hashlib
import io
import json
import zipfile

import pytest

from benchmarks.nitrogenase import import_datasets as importer

HEADER = "&FCI NORB=2, NELEC=2, MS2=0,\n &END\n"
INTEGRALS = "1.2D-1 1 1 1 1\n-3.2 2 1 0 0\n"
CORE = "0.0 0 0 0 0\n"
FCIDUMP = (HEADER + INTEGRALS + CORE).encode("ascii")
REPORT = json.loads((importer.HERE / "verified_hamiltonians.json").read_text())
ENTRIES = {e["id"]: e for e in json.loads(importer.MANIFEST.read_text())["datasets"]}


def test_observed_hash_is_distinct_from_publisher_hash(tmp_path):
    source = tmp_path / "input"
    source.write_bytes(FCIDUMP)
    entry = {
        "id": "test",
        "url": source.as_uri(),
        "doi": "test",
        "filename": "FCIDUMP",
        "format": "fcidump",
        "observed_sha256": importer.digest(source),
    }
    result = importer.acquire(entry, tmp_path)
    assert result["observed_hash_verified"] and not result["publisher_hash_verified"]
    assert result["one_body_records"] == result["two_body_records"] == 1
    assert result["core_energy"] == 0
    target = tmp_path / result["path"]
    target.write_bytes(FCIDUMP.replace(b"-3.2", b"-3.1"))
    with pytest.raises(ValueError, match="observed_sha256"):
        importer.acquire(entry, tmp_path, offline=True)


@pytest.mark.parametrize(
    "records",
    [
        INTEGRALS,
        INTEGRALS + CORE * 2,
        "1 1 1 0 0\n" + CORE,
        "1 1 1 1 1\n" + CORE,
        "1 1 0 1 0\n" + INTEGRALS + CORE,
        "1 3 2 1 1\n" + INTEGRALS + CORE,
        "nan 1 1 0 0\n" + INTEGRALS + CORE,
    ],
)
def test_invalid_integrals(tmp_path, records):
    path = tmp_path / "FCIDUMP"
    path.write_text(HEADER + records)
    with pytest.raises(ValueError):
        importer.inspect_fcidump(path, {})


def test_zip_checks_member_before_replacing_cached_output(tmp_path):
    source = tmp_path / "input.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("FCIDUMP", FCIDUMP)
    entry = {
        "id": "test",
        "url": source.as_uri(),
        "doi": "test",
        "filename": "input.zip",
        "format": "fcidump_zip",
        "member": "FCIDUMP",
        "output": "out",
        "sha256": importer.digest(source),
        "extracted_sha256": "invalid",
    }
    target = tmp_path / "test" / "out"
    target.parent.mkdir()
    target.write_text("previous")
    with pytest.raises(ValueError, match="extracted FCIDUMP"):
        importer.acquire(entry, tmp_path)
    assert target.read_text() == "previous"
    assert not (target.parent / "input.zip").exists()
    entry["extracted_sha256"] = hashlib.sha256(FCIDUMP).hexdigest()
    result = importer.acquire(entry, tmp_path)
    assert target.read_bytes() == FCIDUMP
    assert result["publisher_hash_verified"] and not result["observed_hash_verified"]


def test_corrupt_archive(tmp_path):
    path = tmp_path / "archive.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("member", b"original")
    path.write_bytes(path.read_bytes().replace(b"original", b"modified"))
    with pytest.raises(ValueError, match="corrupt ZIP member"):
        importer.inspect(path, {"format": "zip"})


def test_report_matches_registry():
    assert REPORT["errors"] == []
    assert {r["id"] for r in REPORT["datasets"]} == {
        key for key, e in ENTRIES.items() if e["format"] in ("fcidump", "fcidump_zip")
    }
    for row in REPORT["datasets"]:
        entry = ENTRIES[row["id"]]
        assert row["source"] == entry["url"]
        assert row["sha256"] == entry.get("sha256", entry.get("observed_sha256"))
        assert row.get("extracted_sha256") == entry.get("extracted_sha256")
        for key in ("norb", "nelec", "ms2", "core_energy"):
            assert row[key] == entry[key]
        assert row["records"] == row["one_body_records"] + row["two_body_records"] + 1


@pytest.mark.parametrize("row", REPORT["datasets"], ids=lambda row: row["id"])
def test_cached_hamiltonian_with_pyscf(row):
    path = importer.HERE / "external" / row["path"]
    if "extracted_file" in row:
        path = path.with_name(row["extracted_file"])
    if not path.is_file():
        pytest.skip("requires cached nitrogenase data")
    fcidump = pytest.importorskip("pyscf.tools.fcidump")
    np = pytest.importorskip("numpy")
    assert importer.digest(path) == row.get("extracted_sha256", row["sha256"])
    parsed = fcidump.read(str(path), verbose=False)
    for key in ("NORB", "NELEC", "MS2"):
        assert parsed[key] == row[key.lower()]
    assert parsed["ECORE"] == row["core_energy"]
    assert np.array_equal(parsed["H1"], parsed["H1"].T)
    assert np.count_nonzero(np.tril(parsed["H1"])) == row["one_body_records"]
    assert np.count_nonzero(parsed["H2"]) == row["two_body_records"]


def test_cached_zhai_integrals_match_standalone_inputs():
    entry = ENTRIES["zhai2026"]
    path = importer.HERE / "external" / entry["id"] / entry["filename"]
    if not path.is_file():
        pytest.skip("requires cached Zhai archive")
    rows = {row["id"]: row for row in REPORT["datasets"]}
    prefix = "femoco-scripts-2026-master/00-Integrals/"
    with zipfile.ZipFile(path) as archive:
        assert archive.comment.decode("ascii") == entry["git_commit"].split("/")[-1]
        for dataset, name in (("fe2s2", "Fe2S2.FCIDUMP"), ("fe4s4", "Fe4S4.FCIDUMP")):
            assert (
                hashlib.sha256(archive.read(prefix + name)).hexdigest() == rows[dataset]["sha256"]
            )
        nested = io.BytesIO(archive.read(prefix + "FEMOCO.FCIDUMP.zip"))
        with zipfile.ZipFile(nested) as femoco, femoco.open("FEMOCO.FCIDUMP") as src:
            h = hashlib.sha256()
            for block in iter(lambda: src.read(1024 * 1024), b""):
                h.update(block)
            assert h.hexdigest() == rows["li76"]["extracted_sha256"]
