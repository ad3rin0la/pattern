"""Fetch external nitrogenase benchmarks without vendoring third-party data."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
from urllib.request import Request, urlopen
import zipfile

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "datasets.json"


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_hash(path, entry):
    for alg in ("sha256", "md5"):
        if alg in entry and digest(path, alg) != entry[alg]:
            raise ValueError(f"{entry['id']}: {alg} mismatch")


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
        if not (0 <= e <= 2*n and abs(m) <= min(e, 2*n-e) and (e-m)%2 == 0):
            raise ValueError("invalid electron/spin sector")
        core = []
        count = 0
        for line in f:
            if not line.strip():
                continue
            value, *idx = line.split()
            value = float(value.replace("D", "E").replace("d", "e"))
            idx = tuple(map(int, idx))
            if len(idx) != 4 or not math.isfinite(value) or any(i < 0 or i > n for i in idx):
                raise ValueError("invalid integral record")
            if idx == (0, 0, 0, 0):
                core.append(value)
            count += 1
        if len(core) != 1 or count < 2:
            raise ValueError("expected one scalar/core record and integrals")
        if "core_energy" in entry and abs(core[0] - entry["core_energy"]) > 1e-5:
            raise ValueError("core energy mismatch")
    return dict(fields, core_energy=core[0], records=count)


def inspect(path, entry):
    kind = entry["format"]
    if kind == "fcidump":
        return inspect_fcidump(path, entry)
    if kind in ("zip", "fcidump_zip"):
        with zipfile.ZipFile(path) as z:
            if kind == "zip":
                # Archive is retained intact; verify publisher hash when available.
                if not z.namelist():
                    raise ValueError("empty ZIP")
                return {"archive_members": len(z.namelist())}
            member = entry["member"]
            output = path.parent / entry["output"]
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                staged = Path(tmp) / output.name
                with z.open(member) as src, staged.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                result = inspect_fcidump(staged, entry)
                staged.replace(output)
            return dict(result, extracted_file=output.name,
                        extracted_sha256=digest(output))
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
        verify_hash(target, entry)
        meta = inspect(target, entry)
    else:
        if offline:
            raise FileNotFoundError(target)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / target.name
            request = Request(entry["url"], headers={"User-Agent": "PERC-nitrogenase-benchmark/1"})
            with urlopen(request, timeout=90) as src, staged.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024*1024)
            verify_hash(staged, entry)
            meta = inspect(staged, entry)
            if entry["format"] == "fcidump_zip":
                (staged.parent / entry["output"]).replace(target.parent / entry["output"])
            staged.replace(target)
    return dict(id=entry["id"], source=entry["url"], doi=entry["doi"],
                path=str(target.relative_to(root)), bytes=target.stat().st_size,
                sha256=digest(target), publisher_hash_verified=any(
                    k in entry for k in ("sha256", "md5")), **meta)


def main():
    entries = json.loads(MANIFEST.read_text())["datasets"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "external")
    parser.add_argument("--dataset", action="append", choices=[e["id"] for e in entries])
    parser.add_argument("--all", action="store_true", help="Include optional large archives")
    parser.add_argument("--offline", action="store_true", help="Validate cached files only")
    args = parser.parse_args()
    if args.all and args.dataset:
        parser.error("choose --all or --dataset")
    selected = [e for e in entries if args.all or
                (e["id"] in args.dataset if args.dataset else not e.get("optional"))]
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
