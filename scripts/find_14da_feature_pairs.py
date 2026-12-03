#!/usr/bin/env python3
"""
Scan an LCMSViewer feature export CSV for pairs (i, j) with:
  - |mass_i - mass_j| ~ target Da (default 14.0, within tolerance)
  - abundance ratio within a max factor (default 3x)
  - |RT mean_i - RT mean_j| within max seconds (default 60)

Abundance can be compared using Max I or Intensity (AUC); default: Max I.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

from glycoshift.processing.feature_pairs import PROTON_MASS, feature_mass


@dataclass(frozen=True, slots=True)
class Row:
    row_index: int
    mz: float
    z: int | None
    rt_min: float
    rt_max: float
    rt_mean: float
    max_i: float
    auc: float

    @property
    def mass(self) -> float:
        """
        Compute "molecular mass" from m/z and charge, using the user's requested formula:
          mass = m/z * abs(z) + PROTON_MASS * z
        If z is missing/invalid, fall back to m/z.
        """
        return feature_mass(mz=float(self.mz), z=self.z)


def _load(path: Path) -> list[Row]:
    with path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        if not r.fieldnames:
            raise SystemExit("CSV has no header row")
        # Normalize common header spellings
        h = {k.strip().lower(): k for k in r.fieldnames}
        def col(*names: str) -> str:
            for n in names:
                if n in h:
                    return h[n]
            raise SystemExit(
                f"Missing column; need one of {names!r}. Found: {list(r.fieldnames)}"
            )

        k_mz = col("m/z", "mz")
        k_rtmin = col("rt min", "rt_min")
        k_rtmax = col("rt max", "rt_max")
        k_rtmean = col("rt mean", "rt_mean")
        k_maxi = col("max i", "max_i", "maxi")
        k_auc = col("intensity (auc)", "auc", "intensity_auc")
        # Optional: charge column from newer exports
        k_z = h.get("charge (z)") or h.get("charge") or h.get("z")

        out: list[Row] = []
        for i, d in enumerate(r, start=2):
            try:
                z = None
                if k_z is not None:
                    raw = (d.get(k_z) or "").strip()
                    if raw:
                        # Accept "2", "2.0", etc.
                        z = int(float(raw))
                out.append(
                    Row(
                        row_index=i,
                        mz=float(d[k_mz]),
                        z=z,
                        rt_min=float(d[k_rtmin]),
                        rt_max=float(d[k_rtmax]),
                        rt_mean=float(d[k_rtmean]),
                        max_i=float(d[k_maxi]),
                        auc=float(d[k_auc]),
                    )
                )
            except (KeyError, TypeError, ValueError) as e:
                raise SystemExit(f"Bad row {i} in {path}: {e}") from e
    return out


def _abundance(a: Row, b: Row, use: str) -> tuple[float, float]:
    if use == "auc":
        return (a.auc, b.auc)
    if use == "max_i":
        return (a.max_i, b.max_i)
    raise ValueError(use)


def _abundance_ok(ia: float, ib: float, max_ratio: float) -> bool:
    if ia <= 0 or ib <= 0:
        return False
    lo, hi = (ia, ib) if ia <= ib else (ib, ia)
    return (hi / lo) <= max_ratio


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "csv",
        nargs="?",
        type=Path,
        default=Path("data/export.csv"),
        help="Feature export CSV (default: data/export.csv)",
    )
    ap.add_argument(
        "--dmz",
        type=float,
        default=14.0,
        help="Target mass difference in Da (default: 14). (Flag name kept for backwards compatibility.)",
    )
    ap.add_argument(
        "--dmz-tol",
        type=float,
        default=0.02,
        help="Allowed deviation from target |dmass| in Da (default: 0.02). (Flag name kept for backwards compatibility.)",
    )
    ap.add_argument("--rt-max", type=float, default=60.0, help="Max |dRT mean| in seconds (default: 60)")
    ap.add_argument(
        "--abundance-ratio",
        type=float,
        default=3.0,
        help="Max abundance ratio max/min between the two features (default: 3)",
    )
    ap.add_argument(
        "--abundance",
        choices=("max_i", "auc"),
        default="max_i",
        help="Column used for the abundance filter (default: max_i)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        help="Write matching pairs to this CSV (default: print to stdout only)",
    )
    args = ap.parse_args()
    path: Path = args.csv
    if not path.is_file():
        print(f"Not a file: {path}", file=sys.stderr)
        return 1

    rows = _load(path)
    n = len(rows)
    dmz_t = float(args.dmz)
    dmz_eps = float(args.dmz_tol)
    rt_max = float(args.rt_max)
    r_max = float(args.abundance_ratio)
    use = str(args.abundance)

    lo_d = abs(dmz_t) - dmz_eps
    hi_d = abs(dmz_t) + dmz_eps
    if lo_d < 0:
        lo_d = 0.0

    pairs: list[tuple[Row, Row, float, float, float, float]] = []
    for i in range(n):
        a = rows[i]
        for j in range(i + 1, n):
            b = rows[j]
            dmass = abs(a.mass - b.mass)
            if not (lo_d <= dmass <= hi_d):
                continue
            drt = abs(a.rt_mean - b.rt_mean)
            if drt > rt_max:
                continue
            ia, ib = _abundance(a, b, use)
            if not _abundance_ok(ia, ib, r_max):
                continue
            pairs.append((a, b, dmass, drt, ia, ib))

    # Stable sort: by smaller mass of pair, then by larger
    def sort_key(t: tuple[Row, Row, float, float, float, float]) -> tuple:
        a, b, *_ = t
        m1, m2 = (a.mass, b.mass) if a.mass <= b.mass else (b.mass, a.mass)
        r1, r2 = (a.row_index, b.row_index) if a.mass <= b.mass else (b.row_index, a.row_index)
        return (m1, m2, r1, r2)

    pairs.sort(key=sort_key)

    ab1, ab2 = (
        ("max_i_1", "max_i_2") if use == "max_i" else ("intensity_auc_1", "intensity_auc_2")
    )
    out_fields = [
        "row_i",
        "m/z_i",
        "z_i",
        "mass_i",
        "RT mean_i",
        ab1,
        "row_j",
        "m/z_j",
        "z_j",
        "mass_j",
        "RT mean_j",
        ab2,
        "delta_mass",
        "delta_rt_mean_s",
        "abundance_ratio",
    ]

    def write(w: csv.DictWriter) -> None:
        w.writeheader()
        for a, b, dmass, drt, ia, ib in pairs:
            # Normalize direction: always write the lower-mass feature as *_i.
            # Tie-breaker: keep stable ordering by original CSV row index.
            ai, aj = (a, b)
            if (float(aj.mass), int(aj.row_index)) < (float(ai.mass), int(ai.row_index)):
                ai, aj = (aj, ai)
                ia, ib = (ib, ia)
            # Directional abundance ratio: abundance_j / abundance_i
            abundance_ratio = (float(ib) / float(ia)) if float(ia) > 0 else float("nan")
            w.writerow(
                {
                    "row_i": ai.row_index,
                    "m/z_i": ai.mz,
                    "z_i": ("" if ai.z is None else ai.z),
                    "mass_i": ai.mass,
                    "RT mean_i": ai.rt_mean,
                    ab1: ia,
                    "row_j": aj.row_index,
                    "m/z_j": aj.mz,
                    "z_j": ("" if aj.z is None else aj.z),
                    "mass_j": aj.mass,
                    "RT mean_j": aj.rt_mean,
                    ab2: ib,
                    "delta_mass": dmass,
                    "delta_rt_mean_s": drt,
                    "abundance_ratio": abundance_ratio,
                }
            )

    if args.out is not None:
        with args.out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=out_fields)
            write(w)
        print(f"Wrote {len(pairs)} pairs to {args.out}", file=sys.stderr)
    else:
        w = csv.DictWriter(sys.stdout, fieldnames=out_fields)
        write(w)

    print(
        f"# Scanned {n} features, {len(pairs)} pair(s) match |dmass|~{dmz_t}+/-{dmz_eps} Da, "
        f"|dRT|<={rt_max}s, abundance ratio<={r_max} ({use})",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
