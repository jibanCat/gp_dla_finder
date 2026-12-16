"""Read PR #5's existing diagnostics and interval records, without new GP calls.

Usage: python tally_population.py HANDOFFS_DIRECTORY OUTPUT_DIRECTORY
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

BASE = "PR5-B-paired-605818d"
LLS = "PR5-B-resolve-605818d"
BUDGETS = (4000, 16000, 32000)
SNRS = (1, 2, 5, 10, 20)


def classification(h):
    return "LLS" if h < 19 else ("sub-DLA" if h < 20.3 else "DLA")


def load(path):
    return json.loads(path.read_text())


def save(path, rows):
    with path.open("w", newline="") as file:
        w = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def tally(root, out):
    out.mkdir(parents=True, exist_ok=True)
    paired = root / BASE
    by_fit = defaultdict(list)
    by_component = defaultdict(list)
    continuation = []
    ordered = []
    identities = set()
    for path in sorted((paired / "baseline/records").glob("*.json")):
        r = load(path)
        snr, k, trial = r["snr"], r["k"], r["trial"]
        assert r["panel"] == "baseline" and r["status"] == "ok"
        assert (r["chains"], r["warmup"], r["draws"]) == (4, 2000, 4000)
        assert r["warning"] == (r["max_rhat"] > 1.01)
        assert (k, trial, snr) not in identities
        identities.add((k, trial, snr))
        classes = [classification(h) for h in r["truth"][1::2]]
        by_fit["baseline", str(k), "all", snr, 4000].append(r["warning"])
        if k == 2:
            by_fit["ordered pair", "2", " then ".join(classes), snr, 4000].append(
                r["warning"]
            )
        if trial < 2:
            later = load(paired / "long/records" / path.name)
            for field in ("flux_sha256", "draws_sha256", "truth", "seed"):
                assert r[field] == later[field]
            views = [r] + [later["stages"][str(n)] for n in BUDGETS[1:]]
            for n, view in zip(BUDGETS, views, strict=True):
                by_fit["continuation", str(k), "trials 0 and 1", snr, n].append(
                    view["warning"]
                )
        for j, cls in enumerate(classes, 1):
            z = r["parameters"][f"z_{j}"]
            h = r["parameters"][f"logN_{j}"]
            for label in ("all", cls):
                by_component[label, snr].append((z, h))
            if k == 2:
                ordered.append(
                    dict(
                        view=path.stem,
                        snr=snr,
                        slot=j,
                        blue=classes[0],
                        red=classes[1],
                        warn_fit=int(r["warning"]),
                        warn_z=int(z["rhat"] > 1.01),
                        warn_logN=int(h["rhat"] > 1.01),
                    )
                )
            if trial < 2:
                rec = dict(view=path.stem, slot=j, injected_class=cls)
                for n, view in zip(BUDGETS, views, strict=True):
                    a = view["parameters"][f"logN_{j}"]
                    rec[f"median_{n}"] = a["median"]
                    rec[f"lo_{n}"] = a["intervals"]["0.68"]["lo"]
                    rec[f"hi_{n}"] = a["intervals"]["0.68"]["hi"]
                continuation.append(rec)
    assert identities == {
        (k, t, s) for k in range(1, 5) for t in range(32) for s in SNRS
    }
    assert len(continuation) == 100

    stress = load(paired / "final/stress-summary.json")["stress"]
    assert len(stress) == 60
    for row in stress:
        by_fit["stress", str(row["k"]), row["design"], 5, 4000].append(row["warning"])
    progress = load(root / LLS / "progress.json")["cases"]
    assert len(progress) == 52
    for r in progress.values():
        for n in BUDGETS:
            if r["panel"] == "stress" and n == 4000:
                continue  # the M2 stress group above already includes this prefix
            key = (r["panel"], str(r["k"]), r["group"], 5, n)
            by_fit[key].append(r["budgets"][str(n)]["any"])

    fit_rows = []
    for (panel, count, group, snr, n), flags in sorted(by_fit.items()):
        fit_rows.append(
            dict(
                panel=panel,
                count=count,
                group=group,
                snr=snr,
                retained=n,
                fits=len(flags),
                warned_fits=sum(flags),
            )
        )
    save(out / "fit-warnings.csv", fit_rows)

    components = []
    for (label, snr), pairs in sorted(by_component.items()):
        a = [z["rhat"] > 1.01 for z, h in pairs]
        b = [h["rhat"] > 1.01 for z, h in pairs]
        z68 = [z["intervals"]["0.68"] for z, h in pairs]
        h68 = [h["intervals"]["0.68"] for z, h in pairs]
        components.append(
            dict(
                injected_class=label,
                snr=snr,
                components=len(pairs),
                warn_either=sum(x or y for x, y in zip(a, b, strict=True)),
                warn_z=sum(a),
                warn_logN=sum(b),
                hit68_z=sum(t["hit"] for t in z68),
                hit68_logN=sum(t["hit"] for t in h68),
                straddle_19=sum(t["lo"] < 19 <= t["hi"] for t in h68),
                straddle_20_3=sum(t["lo"] < 20.3 <= t["hi"] for t in h68),
            )
        )
    save(out / "component-tallies.csv", components)
    save(out / "ordered-M2.csv", ordered)
    save(out / "continuation-intervals.csv", continuation)

    grid = load(root / LLS / "accuracy-fine.json")
    misses = []
    for panel, cases in grid.items():
        assert len(cases) == 8 and all(c["stable"] for c in cases)
        for n in BUDGETS:
            fits = [c["fits"][str(n)] for c in cases]
            misses.append(
                dict(
                    panel=panel,
                    snr=5,
                    retained=n,
                    stable=len(cases),
                    warned=sum(f["warning"] for f in fits),
                    miss_z=sum(f["delta"][0] > 0.1 for f in fits),
                    miss_logN=sum(f["delta"][1] > 0.1 for f in fits),
                    miss_either=sum(f["above"] for f in fits),
                )
            )
    save(out / "isolated-LLS-grid.csv", misses)


if __name__ == "__main__":
    tally(Path(sys.argv[1]), Path(sys.argv[2]))
