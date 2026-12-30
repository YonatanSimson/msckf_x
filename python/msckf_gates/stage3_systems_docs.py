"""Writes the reports of stage3_systems_table into README.md (summary) and docs/results.md (every sequence).

Only the text between the markers is replaced.

  python -m msckf_gates.stage3_systems_docs EuRoC TUM-VI UZH-FPV
"""

import argparse
import re
from pathlib import Path

from msckf_gates.common import REPO, gate_out

BEGIN, END = "<!-- systems tables: begin, written by stage3_systems_docs -->", "<!-- systems tables: end -->"
HEADER = ("| Dataset | System | ATE, m | ARE, deg | Yaw drift | Scale error | Scale drift "
          "| NEES yaw* | NEES tilt | NEES position |\n"
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")  # fmt: skip
SUMMARY_COLUMNS = 10


def summary_rows(title: str, report: str) -> list[str]:
    """The report's summary without the finished counts and without the systems that have no common score."""
    over = re.search(r"^Over (\d+ of \d+) sequences", report, re.MULTILINE)
    if not over:
        raise ValueError(f"no summary in the report of {title}")
    table = report[over.end() :].split("\n\n")[1].splitlines()[2:]
    cells = [[c.strip() for c in line.strip("|").split("|")] for line in table]
    if any(len(c) != SUMMARY_COLUMNS for c in cells):
        raise ValueError(f"unexpected summary columns in the report of {title}")
    scored = [[c[0], *c[2:]] for c in cells if c[2] != "-"]
    first = [f"**{title}** ({over.group(1)})"] + [""] * len(scored)
    return [f"| {name} | " + " | ".join(row) + " |" for name, row in zip(first, scored)]


def replace_marked(text: str, new: str) -> str:
    if text.count(BEGIN) != 1 or text.count(END) != 1:
        raise ValueError("the markers of the systems tables are missing")
    before, rest = text.split(BEGIN)
    return f"{before}{BEGIN}\n\n{new.strip()}\n\n{END}{rest.split(END)[1]}"


def write_marked(path: Path, new: str) -> None:
    path.write_text(replace_marked(path.read_text(), new))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("titles", nargs="+")
    titles = ap.parse_args().titles
    reports = {t: (gate_out("stage3_systems_table") / t / "report.md").read_text() for t in titles}
    write_marked(REPO / "README.md", HEADER + "\n".join(r for t in titles for r in summary_rows(t, reports[t])))
    write_marked(REPO / "docs" / "results.md", "\n".join(reports.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
