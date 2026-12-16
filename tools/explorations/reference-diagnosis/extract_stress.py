"""Copy existing paired stress M2 log-column reports, without refitting."""

import csv
import json
import sys
from pathlib import Path

HERE = Path(sys.argv[2])
HERE.mkdir(exist_ok=True, parents=True)
root = Path(sys.argv[1]) / "PR5-B-resolve-605818d"
records = sorted(root.glob("*/stress-M2-*.json"), key=lambda x: x.name)
assert len(records) == 14
with (HERE / "stress-M2-logN.csv").open("w", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(
        [
            "key",
            "slot",
            "injected_class",
            "injected_logN",
            "retained_per_chain",
            "q16",
            "q50",
            "q84",
            "fit_warning",
            "max_Rhat",
            "flux_sha256",
            "archived_record",
        ]
    )
    for path in records:
        data = json.loads(path.read_text())
        s = data["source"]
        assert s["k"] == 2 and s["panel"] == "stress" and s["snr"] == 5
        for j in (1, 2):
            for name, run in [
                ("4000", s),
                ("16000", data["stages"]["16000"]),
                ("32000", data["stages"]["32000"]),
            ]:
                param = run["parameters"][f"logN_{j}"]
                assert param["truth"] == s["truth"][2 * j - 1]
                writer.writerow(
                    [
                        data["key"],
                        j,
                        s["classes"][j - 1],
                        param["truth"],
                        name,
                        *param["quantiles"],
                        run["warning"],
                        run["max_rhat"],
                        s["flux_sha256"],
                        str(path.relative_to(root)),
                    ]
                )
