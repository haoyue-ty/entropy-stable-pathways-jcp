"""Non-destructive WP9 layout fix for Fig. 13(d) (fig10_v6_jcp_preview.{png,pdf}).

Relocates the 'All other schemes: rho_min >= 0.92' annotation in panel (d) to
open upper-center-left whitespace (0.24, 0.955) so PDF font metrics never cause
the upper-left 'Area: E_HF' legend box to overlap it, without modifying the
frozen WP8 script directory.
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WP8_SCRIPT = ROOT / "experiments" / "jcp_revision_v2" / "wp8_v6_review_revision" / "plot_fig10_v6_efficiency_pareto.py"


def main() -> None:
    src = WP8_SCRIPT.read_text(encoding="utf-8")
    old = (
        '    ax.text(0.025, 0.675, r"All other schemes: $\\rho_{\\min}\\geq 0.92$",\n'
        '            transform=ax.transAxes, fontsize=5.8, color=JCP_SLATE, style="italic")'
    )
    new = (
        '    ax.text(0.24, 0.955, r"All other schemes: $\\rho_{\\min}\\geq 0.92$",\n'
        '            transform=ax.transAxes, fontsize=5.8, color=JCP_SLATE, style="italic", ha="left", va="top")'
    )
    if old not in src:
        raise RuntimeError("Target annotation line not found in WP8 script")
    patched = src.replace(old, new, 1)
    ns = {"__file__": str(WP8_SCRIPT), "__name__": "__main__"}
    exec(compile(patched, str(WP8_SCRIPT), "exec"), ns)


if __name__ == "__main__":
    main()
