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


def header_pointing(path: Path) -> tuple[float, float] | None:
    """
    Where the mount says the frame points, in degrees: OBJCTRA/OBJCTDEC
    (sexagesimal, RA in hours) or RA/DEC (degrees when numeric). This is
    what ASTAP on its own starts from, and it describes this frame, where
    a typed-in target position can belong to some other target.
    """
    from astropy.io import fits
    try:
        h = fits.getheader(path)
    except Exception:                                    # noqa: BLE001
        return None
    for rk, dk in (("OBJCTRA", "OBJCTDEC"), ("RA", "DEC")):
        r, d = h.get(rk), h.get(dk)
        if r is None or d is None:
            continue
        try:
            if isinstance(r, str):
                return _sexagesimal(r) * 15.0, _sexagesimal(d)
            return float(r), float(d)
        except (TypeError, ValueError):
            continue
    return None


def _sexagesimal(text: str) -> float:
    parts = text.replace(":", " ").split()
    sign = -1.0 if parts[0].startswith("-") else 1.0
    vals = [abs(float(x)) for x in parts] + [0.0, 0.0]
    if len(parts) == 1:
        return sign * vals[0]
    return sign * (vals[0] + vals[1] / 60.0 + vals[2] / 3600.0)


def _sep_deg(ra1, dec1, ra2, dec2) -> float:
    import math
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    c = (math.sin(d1) * math.sin(d2)
         + math.cos(d1) * math.cos(d2) * math.cos(r1 - r2))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def solved_centre(path: Path) -> tuple[float, float] | None:
    """RA/Dec of the frame's middle pixel from its WCS."""
    from astropy.io import fits
    from astropy.wcs import WCS
    try:
        h = fits.getheader(path)
        w = WCS(h)
        ra, dec = w.all_pix2world((h["NAXIS1"] - 1) / 2,
                                  (h["NAXIS2"] - 1) / 2, 0)
        return float(ra), float(dec)
    except Exception:                                    # noqa: BLE001
        return None


def _strip_wcs(path: Path) -> None:
    """Take a rejected solution back out, so it isn't mistaken for a good
    one on a re-run (solve skips frames that already carry a WCS)."""
    from astropy.io import fits
    prefixes = ("CTYPE", "CRPIX", "CRVAL", "CDELT", "CROTA", "CUNIT", "CD1_",
                "CD2_", "PC1_", "PC2_", "PLTSOLVD", "A_", "B_", "AP_", "BP_")
    with fits.open(path, mode="update",
                   do_not_scale_image_data=True) as hdul:
        h = hdul[0].header
        for k in [k for k in h.keys() if k.startswith(prefixes)]:
            del h[k]


# A guess at the field height must not cost minutes: a right guess solves in
# about a second, while a guess too small can grind ASTAP for over a minute.
LADDER_TIMEOUT = 20
# Common amateur fields first, then outward, so the usual case is quick.
LADDER_ORDER = sorted(FOV_LADDER, key=lambda f: abs(f / 0.4 - 1)
                      if f >= 0.4 else abs(0.4 / f - 1))


def _solve_with_ladder(path: Path, astap: str, ra_deg, dec_deg,
                       radius_deg) -> float | None:
    """
    Try FOV_LADDER heights until one solves and a second solve, hinted at a
    different height, agrees on where and how big the field is. Returns the
    measured height, or None.

    The check is for false matches: with a wrong or far-off position and a
    tiny hinted field, ASTAP can "solve" to a patch of sky that only shares
    a few star patterns with the frame (Dennis's frames, hinted 60 deg off,
    solved at 0.045 deg to a different spot every frame). A real solution
    comes back the same from any hint within ASTAP's window; a chance match
    of patterns at one scale does not repeat at another. Quiet throughout:
    a miss at the wrong scale is expected, not a failure worth printing.
    """
    import contextlib
    import io
    quiet = contextlib.redirect_stdout
    for fov in LADDER_ORDER:
        with quiet(io.StringIO()):
            ok = solve_file(path, astap, ra_deg, dec_deg, radius_deg, fov,
                            timeout=LADDER_TIMEOUT)
        found = ok and solved_fov_deg(path)
        first = ok and solved_centre(path)
        if not (found and first):
            if ok:
                _strip_wcs(path)
            continue
        # Confirm at the measured height itself: the likeliest hint to solve
        # a real field, and still a different one from the ladder's, unless
        # the two nearly coincide. (1.25x the measured height failed the
        # confirmation, and so the frame, on Dennis's ASTAP.)
        hint2 = found if abs(found / fov - 1) > 0.05 else found * 1.15
        with quiet(io.StringIO()):
            again = solve_file(path, astap, ra_deg, dec_deg, radius_deg,
                               hint2, timeout=LADDER_TIMEOUT)
        second = again and solved_centre(path)
        found2 = again and solved_fov_deg(path)
        if (second and found2 and abs(found2 / found - 1) < 0.03
                and _sep_deg(*first, *second) < 0.1 * found):
            return found
        _strip_wcs(path)
    return None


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

    # Start ASTAP where the frames say the telescope pointed, as ASTAP on
    # its own does. A typed-in target position far from that is a stale
    # one (Dennis's run: RA/Dec fields 60 deg off WASP-12 gave no solves,
    # then false ones), and run would refuse it anyway.
    pointing = header_pointing(paths[0])
    given = (ra_deg, dec_deg) if None not in (ra_deg, dec_deg) else None
    if pointing and given:
        off = _sep_deg(ra_deg, dec_deg, *pointing)
        if off > 2.0:
            print(f"  WARNING: the target RA/Dec given ({ra_deg:.4f}, "
                  f"{dec_deg:.4f}) is {off:.0f} deg from where the frames "
                  f"say the telescope pointed ({pointing[0]:.4f}, "
                  f"{pointing[1]:.4f}). Solving near the telescope's "
                  f"pointing; correct the target RA/Dec before running "
                  f"photometry (it is likely left from another target).")
            ra_deg, dec_deg = pointing
    elif pointing:
        ra_deg, dec_deg = pointing

    def unsolved(p: Path) -> bool:
        if not inspect(p).has_wcs:
            return True
        # A stored solution far from the frame's own pointing is a false
        # one (from an earlier run hinted at the wrong place); solve again.
        here, c = header_pointing(p), solved_centre(p)
        if here and c and _sep_deg(*here, *c) > 2.0:
            print(f"  {p.name}: its stored solution is "
                  f"{_sep_deg(*here, *c):.0f} deg from its pointing; "
                  f"solving it again")
            _strip_wcs(p)
            return True
        return False

    todo = [p for p in paths if not skip_solved or unsolved(p)]
    if not fov_deg and todo:
        fov_deg = header_fov_deg(todo[0])
        if fov_deg:
            print(f"  field height {fov_deg:.3f} deg from the header "
                  f"(FOCALLEN and pixel size)")
    if not fov_deg and todo:
        # A re-run: the frames already solved measure the field exactly.
        # Searching afresh on the few left over (Dennis's frame 1, the one
        # that failed the search the first time) only fails them again.
        already = [p for p in paths if p not in todo][:5]
        done = [f for f in map(solved_fov_deg, already) if f]
        if done:
            fov_deg = sorted(done)[len(done) // 2]
            print(f"  field height {fov_deg:.3f} deg, measured from the "
                  f"frames already solved")
    if not fov_deg:
        print("  field height unknown (no --fov, and the header has no "
              "FOCALLEN); searching for it on the first frames")
    else:
        print(f"  field height {fov_deg:.3f} deg passed to ASTAP")
    # The scale is settled once a frame solves with it.
    settled = False
    ladder_left = LADDER_FRAMES
    missed = []          # failed before the scale was settled: retry later

    solved = failed = 0
    for i, p in enumerate(paths, 1):
        if skip_solved and p not in todo:
            solved += 1
            continue
        ok = bool(fov_deg) and solve_file(p, astap, ra_deg, dec_deg,
                                          radius_deg, fov_deg)
        if not ok and not settled:
            missed.append(p)
        if not ok and not settled and ladder_left > 0:
            ladder_left -= 1
            found = _solve_with_ladder(p, astap, ra_deg, dec_deg, radius_deg)
            ok = bool(found)
            if ok and fov_deg:
                print(f"  WARNING: {p.name} would not solve at the "
                      f"{fov_deg:.3f} deg field height given, but did at "
                      f"its measured {found:.3f} deg; using that for the "
                      f"rest. Correct the FOV setting if it is wrong for "
                      f"this camera.")
            elif ok:
                print(f"  field height {found:.3f} deg, measured from "
                      f"{p.name}; using it for the rest (pass --fov "
                      f"{found:.2f} to skip the search)")
            if ok:
                fov_deg = found
        if ok and not settled and given:
            c = solved_centre(p)
            if c and _sep_deg(*given, *c) > 0.75 * fov_deg:
                print(f"  WARNING: the target RA/Dec given ({given[0]:.4f}, "
                      f"{given[1]:.4f}) is not in the solved field (centre "
                      f"{c[0]:.4f}, {c[1]:.4f}); photometry will refuse it. "
                      f"Look the target up again or correct the RA/Dec.")
        settled = settled or (ok and bool(fov_deg))
        solved += ok
        failed += not ok
        if i % 25 == 0 or i == len(paths):
            print(f"  {i}/{len(paths)} frames — {solved} solved, {failed} failed")

    # Frames that failed while the field height was still being searched
    # for get one more try at the height that worked for the rest.
    retry = [p for p in missed if settled and not inspect(p).has_wcs]
    for p in retry:
        if solve_file(p, astap, ra_deg, dec_deg, radius_deg, fov_deg):
            solved += 1
            failed -= 1
            print(f"  {p.name}: solved on a retry at {fov_deg:.3f} deg")
    return solved, failed
