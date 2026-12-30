"""Synthetic data for the scripts of the user manual: `python make_data.py`.

Writes four folders into the current one, each with the grids of an ascending and a descending track:

    rupture    a strike-slip earthquake that breaks the surface
    mapped     the same earthquake, with a mapped trace about 300 m off
    dike       a dike that opens below the surface
    buried     a blind thrust

All but `buried` get a trace, `fault.txt`. It is a few kilometres longer than the source, because the inversions hold slip
near zero at the fault's ends.
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "full_inversion"))
from run import make_demo  # noqa: E402

TRACES = {
    "rupture": ["39.8896 11.8913", "40.1105 12.1087"],
    "mapped": ["39.8890 11.8919", "39.9153 11.9204", "39.9421 11.9483", "39.9711 11.9741", "40.0017 11.9984",
               "40.0304 12.0245", "40.0572 12.0524", "40.0819 12.0825", "40.1086 12.1106"],
    "dike": ["39.9877 11.9287", "40.0132 12.0712"],             # where its plane would reach the surface
}

if __name__ == "__main__":
    for name in ("rupture", "dike", "buried"):
        make_demo(name, Path(name))
    shutil.copytree("rupture", "mapped", dirs_exist_ok=True)
    for name, rows in TRACES.items():
        Path(name, "fault.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("wrote rupture, mapped, dike and buried")
