"""Score paired QM/MM measurements. Uses only the standard library."""
import argparse
import csv
import json
import math
from pathlib import Path

# Unit, initial and advanced engineering goals.
GOALS = {
    "relative": ("kcal/mol", 1, .2),
    "interaction": ("kcal/mol", .5, .1),
    "barrier": ("kcal/mol", 2, .5),
    "force": ("kcal/mol/A", 1, .2),
    "bond": ("A", .02, .005),
    "angle": ("degree", 2, .5),
    "metal_distance": ("A", .05, .01),
    "spin": ("kcal/mol", 2, .5),
    "switch": ("kcal/mol/A", .1, .01),
    "gradient": ("Eh/bohr", 1e-4, 1e-6),
}


def catalog():
    with Path(__file__).with_name("cases.csv").open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def vector(values):
    if not isinstance(values, list) or not values or not all(
        type(x) in (int, float) and math.isfinite(x) for x in values
    ):
        raise ValueError("Expected a nonempty finite numeric array")
    return values


def score(row):
    case = next((c for c in catalog() if c["id"] == row["id"]), None)
    if not case:
        raise ValueError("Unknown case")
    metric = row.get("metric", case["metric"])
    unit, initial, advanced = GOALS[metric]
    a, b = vector(row["prediction"]), vector(row["reference"])
    if len(a) != len(b) or row["unit"] != unit:
        raise ValueError("Unmatched samples or units")
    errors = [abs(x - y) for x, y in zip(a, b)]
    if metric == "switch":
        if len(a) % 3:
            raise ValueError("Expected XYZ triples")
        value = max(math.hypot(*errors[i:i+3]) for i in range(0, len(a), 3))
    elif metric == "force":
        value = math.hypot(*errors) / math.sqrt(len(a))
    elif metric == "gradient":
        value = max(errors)
    else:
        value = math.fsum(errors) / len(errors)
    result = dict(id=row["id"], metric=metric, unit=unit, error=value,
                  initial=value <= initial, advanced=value <= advanced,
                  primary=metric == case["metric"])
    for key, name in (("residuals", "contraction"), ("qm_atoms", "compression"),
                      ("seconds", "time_ratio")):
        if key in row:
            first, second = vector(row[key])
            if first <= 0 or second < 0 or (key != "residuals" and second == 0):
                raise ValueError("Invalid ratio inputs")
            result[name] = second / first if key == "residuals" else first / second
    for key, name in (("spectrum", "tail_squared"), ("innovation", "new_rank")):
        if key in row:
            s = sorted(vector(row[key]), reverse=True)
            if min(s) < 0:
                raise ValueError("Negative singular value")
            if key == "spectrum":
                r = row["rank"]
                if type(r) is not int or not 0 <= r <= len(s):
                    raise ValueError("Invalid rank")
                result[name] = math.fsum(x*x for x in s[r:])
            else:
                eps = vector([row["epsilon"]])[0]
                if eps < 0:
                    raise ValueError("Negative tolerance")
                result[name] = sum(x > eps for x in s)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", nargs="?", type=Path)
    args = parser.parse_args()
    output = catalog()
    if args.measurements:
        rows = json.loads(args.measurements.read_text(encoding="utf8"))
        output = [score(row) for row in rows]
    print(json.dumps(output, indent=2, allow_nan=False))
