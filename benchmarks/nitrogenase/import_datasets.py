"""Fetch external nitrogenase benchmarks without vendoring third-party data."""

import argparse
import hashlib
import json
import math
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "datasets.json"


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_hash(path, entry):
    sha256 = digest(path)
    for key in ("sha256", "observed_sha256"):
        if key in entry and sha256 != entry[key]:
            raise ValueError(f"{entry['id']}: {key} mismatch")
    if "md5" in entry and digest(path, "md5") != entry["md5"]:
        raise ValueError(f"{entry['id']}: md5 mismatch")
    return sha256


def inspect_fcidump(path, entry):
    # Stream records; do not allocate a dense four-index tensor.
    with path.open(encoding="ascii") as f:
        header = ""
        for _ in range(10000):
            line = f.readline()
            if not line:
                raise ValueError("missing FCIDUMP header terminator")
            header += line
            if "/" in line or re.search(r"&END\b", line, re.I):
                break
        else:
            raise ValueError("oversized FCIDUMP header")
        if not re.search(r"&FCI\b", header, re.I):
            raise ValueError("not an FCIDUMP")
        fields = {}
        for key in ("NORB", "NELEC", "MS2"):
            m = re.search(r"\b" + key + r"\s*=\s*(-?\d+)", header, re.I)
            if not m:
                raise ValueError(f"missing {key}")
            fields[key.lower()] = int(m.group(1))
            if key.lower() in entry and fields[key.lower()] != entry[key.lower()]:
                raise ValueError(f"{key} mismatch: {fields[key.lower()]}")
        n, e, m = (fields[k] for k in ("norb", "nelec", "ms2"))
        if not (0 <= e <= 2 * n and abs(m) <= min(e, 2 * n - e) and (e - m) % 2 == 0):
            raise ValueError("invalid electron/spin sector")
        core = None
        one_body = two_body = 0
        for line in f:
            if not line.strip():
                continue
            value, *idx = line.split()
            value = float(value.replace("D", "E").replace("d", "e"))
            idx = tuple(map(int, idx))
            if len(idx) != 4 or not math.isfinite(value) or any(i < 0 or i > n for i in idx):
                raise ValueError("invalid integral record")
            if core is not None:
                raise ValueError("unexpected record after scalar/core energy")
            if idx == (0, 0, 0, 0):
                core = value
            elif idx[0] and idx[1] and idx[2:] == (0, 0):
                one_body += 1
            elif all(idx):
                two_body += 1
            else:
                raise ValueError("invalid integral index pattern")
        if core is None or not one_body or not two_body:
            raise ValueError("expected one- and two-body integrals and a final scalar/core record")
        if "core_energy" in entry and abs(core - entry["core_energy"]) > 1e-5:
            raise ValueError("core energy mismatch")
    return dict(
        fields,
        core_energy=core,
        records=one_body + two_body + 1,
        one_body_records=one_body,
        two_body_records=two_body,
    )


def inspect(path, entry):
    kind = entry["format"]
    if kind == "fcidump":
        return inspect_fcidump(path, entry)
    if kind in ("zip", "fcidump_zip"):
        with zipfile.ZipFile(path) as z:
            if kind == "zip":
                if not any(not info.is_dir() and info.file_size for info in z.infolist()):
                    raise ValueError("empty ZIP")
                bad = z.testzip()
                if bad is not None:
                    raise ValueError(f"corrupt ZIP member: {bad}")
                return {"archive_members": len(z.namelist())}
            member = entry["member"]
            output = path.parent / entry["output"]
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                staged = Path(tmp) / output.name
                with z.open(member) as src, staged.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted_sha256 = digest(staged)
                if "extracted_sha256" in entry and extracted_sha256 != entry["extracted_sha256"]:
                    raise ValueError("extracted FCIDUMP sha256 mismatch")
                result = inspect_fcidump(staged, entry)
                staged.replace(output)
            return dict(result, extracted_file=output.name, extracted_sha256=extracted_sha256)
    if kind == "cif":
        with path.open("rb") as f:
            head = f.read(65536)
        if not re.search(rb"(?im)^data_3U7Q\s*$", head):
            raise ValueError("not the expected mmCIF entry")
        return {"pdb_id": "3U7Q"}
    raise ValueError(f"unknown format {kind}")


def acquire(entry, root, offline=False):
    target = root / entry["id"] / entry["filename"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        sha256 = verify_hash(target, entry)
        meta = inspect(target, entry)
    else:
        if offline:
            raise FileNotFoundError(target)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / target.name
            request = Request(entry["url"], headers={"User-Agent": "PERC-nitrogenase-benchmark/1"})
            with urlopen(request, timeout=90) as src, staged.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            sha256 = verify_hash(staged, entry)
            meta = inspect(staged, entry)
            if entry["format"] == "fcidump_zip":
                (staged.parent / entry["output"]).replace(target.parent / entry["output"])
            staged.replace(target)
    return dict(
        id=entry["id"],
        source=entry["url"],
        doi=entry["doi"],
        path=str(target.relative_to(root)),
        bytes=target.stat().st_size,
        sha256=sha256,
        publisher_hash_verified=any(k in entry for k in ("sha256", "md5")),
        observed_hash_verified="observed_sha256" in entry,
        **meta,
    )


def main():
    entries = json.loads(MANIFEST.read_text())["datasets"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "external")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--dataset", action="append", choices=[e["id"] for e in entries])
    selection.add_argument("--all", action="store_true", help="Include optional large archives")
    selection.add_argument("--hamiltonians", action="store_true", help="Only the five FCIDUMPs")
    parser.add_argument("--offline", action="store_true", help="Validate cached files only")
    args = parser.parse_args()
    if args.hamiltonians:
        selected = [e for e in entries if e["format"] in ("fcidump", "fcidump_zip")]
    elif args.dataset:
        selected = [e for e in entries if e["id"] in args.dataset]
    else:
        selected = [e for e in entries if args.all or not e.get("optional")]
    args.root.mkdir(parents=True, exist_ok=True)
    results, errors = [], []
    for entry in selected:
        try:
            result = acquire(entry, args.root, args.offline)
            results.append(result)
            print(json.dumps(result), flush=True)
        except Exception as exc:
            errors.append({"id": entry["id"], "error": str(exc)})
            print(json.dumps(errors[-1]), flush=True)
    report = {"datasets": results, "errors": errors}
    dest = args.root / "import_report.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(dest)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
