"""
Plate solving and WCS inspection.

ASIAIR (and most capture software) plate solves for *pointing* — to slew and
center the target — but the solution usually isn't written into the saved
light frames. Those frames carry the mount's reported coordinates
(OBJCTRA/OBJCTDEC), not a true WCS.

transitphot locates the target and comparison stars by coordinate, so it
needs a real WCS: CRVAL/CRPIX and a CD or PC matrix. This module wraps ASTAP
to write one into each frame, and provides a check so you find out before a
long run rather than during it.

Order of operations:
    capture -> transitphot calibrate -> transitphot solve -> transitphot run

Solving after calibration means the solved headers travel with the frames you
actually measure.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .photometry import fits_files

WCS_KEYS = ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2")
ROT_KEYS = ("CD1_1", "CD1_2", "CD2_1", "CD2_2", "PC1_1", "CDELT1")


@dataclass
class WcsReport:
    path: Path
    has_wcs: bool
    ra_deg: float | None = None
    dec_deg: float | None = None
    note: str = ""


def inspect(path: Path) -> WcsReport:
    """Does this frame carry a usable WCS?"""
    from astropy.io import fits

    try:
        h = fits.getheader(path)
    except Exception as exc:                            # noqa: BLE001
        return WcsReport(path, False, note=f"unreadable: {exc}")

    has_core = all(k in h for k in WCS_KEYS)
    has_rot = any(k in h for k in ROT_KEYS)
    if has_core and has_rot:
        crval1, crval2 = float(h["CRVAL1"]), float(h["CRVAL2"])
        # A solve that failed (or never ran) can still leave every WCS
        # keyword present with a placeholder value - (0, 0) is the one
        # actually seen in the wild (N.I.N.A. embeds WCS keywords in every
        # sub, filled with this placeholder when that particular frame was
        # never individually solved). (0, 0) is a real point on the sky,
        # but landing there exactly, on every frame, for a target nowhere
        # near it, is not a coincidence worth trusting.
        if abs(crval1) < 1e-6 and abs(crval2) < 1e-6:
            return WcsReport(path, False, note="WCS present but points at "
                             "(0, 0) - a placeholder, not a real solve")
        return WcsReport(path, True, crval1, crval2)

    hint = ""
    if h.get("OBJCTRA") or h.get("RA"):
        hint = ("has mount coordinates (OBJCTRA/RA) but no WCS — "
                "pointing info only, needs solving")
    elif not has_core:
        hint = "no WCS keywords"
    else:
        hint = "WCS incomplete (no CD/PC matrix)"
    return WcsReport(path, False, note=hint)


def inspect_dir(directory: Path) -> list[WcsReport]:
    return [inspect(p) for p in fits_files(directory)]


def find_astap() -> str | None:
    """Locate the ASTAP executable on PATH or in common install locations."""
    for name in ("astap", "astap_cli", "astap.exe", "astap_cli.exe"):
        found = shutil.which(name)
        if found:
            return found
    candidates = [
        Path(r"C:\Program Files\astap\astap.exe"),
        Path(r"C:\Program Files (x86)\astap\astap.exe"),
        Path("/usr/bin/astap"), Path("/usr/local/bin/astap"),
        Path("/opt/astap/astap"),
        Path("/Applications/ASTAP.app/Contents/MacOS/astap"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def _astap_report(path: Path) -> dict[str, str] | None:
    """
    Parse ASTAP's own companion report (same basename, .ini extension).

    Authoritative, and catches a failure mode neither the return code nor
    the header can: seen in the wild on a real "Not enough stars" failure,
    ASTAP exited 0 and -update still left the FITS file with a complete-
    looking WCS (CRVAL at (0, 0), a placeholder) even though its own
    report says PLTSOLVD=F. Both of this project's other signals said
    "success" for a solve ASTAP itself explicitly failed.
    """
    report = path.with_suffix(".ini")
    if not report.exists():
        return None
    out: dict[str, str] = {}
    try:
        for line in report.read_text(errors="replace").splitlines():
            if "=" in line:
                k, _, v = line.partition("=")
                out[k.strip().upper()] = v.strip()
    except Exception:                                    # noqa: BLE001
        return None
    return out


def solve_file(path: Path, astap: str, ra_deg: float | None = None,
               dec_deg: float | None = None, radius_deg: float = 10.0,
               fov_deg: float | None = None, timeout: int = 120) -> bool:
    """
    Solve one frame and write the WCS back into its header (-update).

    Passing an approximate RA/Dec (from your TransitPlanner plan) and a
    search radius makes solving dramatically faster: ASTAP starts near the
    right place instead of searching the whole sky. Passing fov_deg matters
    even more than that: without it ASTAP has to guess the plate scale
    blind, and a wrong guess (seen in the wild: "Very large FOV, use W08
    database!" on a perfectly normal ~1 deg field) can fail a solve that a
    correct scale hint would have found in seconds.
    """
    cmd = [astap, "-f", str(path), "-update"]
    if ra_deg is not None and dec_deg is not None:
        # ASTAP takes RA in hours for -ra
        cmd += ["-ra", f"{ra_deg / 15.0:.6f}", "-spd", f"{dec_deg + 90.0:.6f}",
                "-r", str(radius_deg)]
    if fov_deg:
        cmd += ["-fov", f"{fov_deg:.4f}"]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"[solve] {path.name}: timed out after {timeout}s")
        return False
    if res.returncode != 0:
        msg = (res.stdout or res.stderr or "").strip().splitlines()
        print(f"[solve] {path.name}: failed ({msg[-1] if msg else 'no output'})")
        return False
    report = _astap_report(path)
    if report is not None and report.get("PLTSOLVD", "").upper() not in ("T", "TRUE", "1"):
        why = report.get("ERROR") or report.get("WARNING") or "PLTSOLVD=F"
        print(f"[solve] {path.name}: failed ({why})")
        return False
    return inspect(path).has_wcs


# Field heights to try when nothing says what the field is. ASTAP solves
# when its hint is within about 0.6-1.4x the true height (measured on a
# 0.175 deg WASP-12 field: 0.10-0.25 solved, 0.35 did not), so steps of
# 1.4x always land one try inside that window, from 3 arcmin to 4 deg.
FOV_LADDER = (0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.56, 0.8, 1.1, 1.6,
              2.2, 3.1, 4.3)
# Frames to spend the ladder on before giving up on finding the scale:
# the first frames of a night can be clouded or trailed.
LADDER_FRAMES = 3


def header_fov_deg(path: Path) -> float | None:
    """
    Field height in degrees from FOCALLEN and XPIXSZ x NAXIS2, or None.
    XPIXSZ is the pixel size after binning (SBIG/MaxIm convention, which
    N.I.N.A. and TheSkyX follow), so NAXIS2 of the binned frame matches it.
    """
    from astropy.io import fits
    try:
        h = fits.getheader(path)
        fl = float(h.get("FOCALLEN") or 0)
        pix = float(h.get("YPIXSZ") or h.get("XPIXSZ") or 0)
        ny = float(h.get("NAXIS2") or 0)
    except Exception:                                    # noqa: BLE001
        return None
    if fl > 0 and pix > 0 and ny > 0:
        return 57.29578 * pix * ny / 1000.0 / fl
    return None


def solved_fov_deg(path: Path) -> float | None:
    """Field height in degrees measured from a frame's own solved WCS."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_scales
    try:
        h = fits.getheader(path)
        scale = float(proj_plane_pixel_scales(WCS(h)).mean())
        return scale * float(h["NAXIS2"])
    except Exception:                                    # noqa: BLE001
        return None


def _solve_with_ladder(path: Path, astap: str, ra_deg, dec_deg,
                       radius_deg) -> bool:
    """Try every FOV_LADDER height until one solves. Quiet: a miss at the
    wrong scale is expected, not a failure worth printing."""
    import contextlib
    import io
    for fov in FOV_LADDER:
        with contextlib.redirect_stdout(io.StringIO()):
            ok = solve_file(path, astap, ra_deg, dec_deg, radius_deg, fov)
        if ok:
            return True
    return False


def solve_dir(directory: Path, ra_deg: float | None = None,
              dec_deg: float | None = None, radius_deg: float = 10.0,
              fov_deg: float | None = None, skip_solved: bool = True
              ) -> tuple[int, int]:
    """
    Solve every frame in a directory. Returns (solved, failed).

    Frames that already carry a WCS are skipped by default, so re-running
    after a partial failure only works on what's left.

    ASTAP needs the field height to within about 40%, and left to itself
    uses whatever its own settings hold (0.4 deg here), not the field in
    the frame. So the height is, in order: the one given, the header's
    (FOCALLEN and pixel size), or, failing both, found by trying a ladder
    of heights on the first frames and measuring the solved one. Dennis
    Conti's WASP-12 frames (TheSkyX, no FOCALLEN, 0.175 deg) failed every
    solve that way while ASTAP on its own, set to 0.18 deg, solved them.
    A given or header height that fails on the first frames is checked
    the same way, since a stale value fails just as surely as none.
    """
    astap = find_astap()
    if not astap:
        raise RuntimeError(
            "ASTAP not found. Install it from https://www.hnsky.org/astap.htm "
            "(plus a star database such as D50), and make sure the executable "
            "is on your PATH."
        )
    paths = fits_files(directory)
    if not paths:
        raise FileNotFoundError(f"No FITS files in {directory}")

    todo = [p for p in paths if not (skip_solved and inspect(p).has_wcs)]
    if not fov_deg and todo:
        fov_deg = header_fov_deg(todo[0])
        if fov_deg:
            print(f"  field height {fov_deg:.3f} deg from the header "
                  f"(FOCALLEN and pixel size)")
    if not fov_deg:
        print("  field height unknown (no --fov, and the header has no "
              "FOCALLEN); searching for it on the first frames")
    else:
        print(f"  field height {fov_deg:.3f} deg passed to ASTAP")
    # The scale is settled once a frame solves with it.
    settled = False
    ladder_left = LADDER_FRAMES

    solved = failed = 0
    for i, p in enumerate(paths, 1):
        if skip_solved and p not in todo:
            solved += 1
            continue
        ok = bool(fov_deg) and solve_file(p, astap, ra_deg, dec_deg,
                                          radius_deg, fov_deg)
        if not ok and not settled and ladder_left > 0:
            ladder_left -= 1
            ok = _solve_with_ladder(p, astap, ra_deg, dec_deg, radius_deg)
            if ok:
                found = solved_fov_deg(p)
                if found:
                    if fov_deg:
                        print(f"  WARNING: {p.name} would not solve at the "
                              f"{fov_deg:.3f} deg field height given, but "
                              f"did at its measured {found:.3f} deg; using "
                              f"that for the rest. Correct the FOV "
                              f"setting if it is wrong for this camera.")
                    else:
                        print(f"  field height {found:.3f} deg, measured "
                              f"from {p.name}; using it for the rest "
                              f"(pass --fov {found:.2f} to skip the search)")
                    fov_deg = found
        settled = settled or (ok and bool(fov_deg))
        solved += ok
        failed += not ok
        if i % 25 == 0 or i == len(paths):
            print(f"  {i}/{len(paths)} frames — {solved} solved, {failed} failed")
    return solved, failed
