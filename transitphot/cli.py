"""
transitphot — command line entry point.

    transitphot calibrate --lights ./lights --darks ./darks --flats ./flats
    transitphot run --lights ./lights/calibrated --ra 343.041 --dec 35.447 \
                    --target-mag 10.2 --out curve.csv
    transitphot plan 1467 --token <api-token>     # pull a plan from the app
"""

from __future__ import annotations

import argparse
import sys
import csv
from pathlib import Path

import numpy as np


def pier_side(hdr) -> str:
    """
    The pier side a frame records, lower case, or "" if none. PIERSIDE is
    the ASCOM/N.I.N.A./MaxIm keyword. TheSkyX writes BTP ("Beyond the
    pole", 1 or 0) instead (Dennis Conti's WASP-12 frames), so without
    reading it every TheSkyX run fell back to the computed meridian
    crossing. Beyond the pole is the OTA on the west side of the pier,
    looking east, so 1 maps to ASCOM's "west"; only a change matters here.
    """
    side = str(hdr.get("PIERSIDE", "") or "").strip().lower()
    if side:
        return side
    btp = hdr.get("BTP")
    if btp is None or str(btp).strip() == "":
        return ""
    try:
        return "west" if int(float(str(btp).strip())) else "east"
    except ValueError:
        return {"t": "west", "f": "east"}.get(str(btp).strip()[:1].lower(), "")


def cmd_calibrate(args):
    from .calibrate import calibrate_night
    written = calibrate_night(
        Path(args.lights),
        Path(args.bias) if args.bias else None,
        Path(args.darks) if args.darks else None,
        Path(args.flats) if args.flats else None,
        Path(args.out) if args.out else None,
        rebin_flats=getattr(args, "rebin_flats", False),
    )
    print(f"Calibrated {len(written)} frames -> {written[0].parent if written else '-'}")


def cmd_run(args):
    if not getattr(args, "lights", None):
        raise SystemExit("--lights is required")
    import warnings
    from astropy.wcs import FITSFixedWarning
    # ASIAIR headers lack MJD-OBS; astropy derives it from DATE-OBS and says
    # so for every frame. Correct behavior, useless as 243 lines of output.
    warnings.simplefilter("ignore", FITSFixedWarning)
    # astroquery's own import chain pulls in astropy submodules (samp,
    # the old test runner) that astropy itself has deprecated - noise
    # about astropy's internals, not anything this project or a user did.
    try:
        from astropy.utils.exceptions import AstropyDeprecationWarning
        warnings.simplefilter("ignore", AstropyDeprecationWarning)
    except ImportError:                                  # noqa: BLE001
        pass
    from . import photometry as ph
    from . import compstars as cs
    from astropy.io import fits

    paths = ph.fits_files(args.lights)
    if not paths:
        raise SystemExit(f"No FITS files in {args.lights}")
    # All products land in one folder per target, so a night's results stay
    # together instead of scattering across the working directory.
    stem = Path(args.out).stem
    folder = (Path(args.outdir) if args.outdir else Path(
        args.target_name or f"target_{args.ra:.4f}{args.dec:+.4f}")).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    args.out = str(folder / Path(args.out).name)
    if args.plot:
        args.plot = str(folder / Path(args.plot).name)
    print(f"Results -> {folder.resolve()}")

    paths, strays = ph.filter_session_frames(paths)
    if strays:
        print(f"Ignoring {len(strays)} frame(s) outside the main session "
              f"(e.g. {strays[0].name})")
    print(f"{len(paths)} frames")

    # The frames know which filter they were taken through. A mismatch with
    # the command line is easy to make when switching targets, and it is not
    # cosmetic: the filter sets the color tolerance for matching comparison
    # stars, and it is what the AAVSO report declares.
    hdr_filter, mixed_filters = ph.session_filter(paths)
    if hdr_filter:
        if mixed_filters:
            print(f"WARNING: the frames use more than one filter "
                  f"(mostly {hdr_filter}). A band change mid-series puts a "
                  f"step in the light curve — check the session.")
        if not args.filter_band:
            args.filter_band = hdr_filter
            print(f"Filter {hdr_filter} (from the frame headers)")
        elif args.filter_band.strip().upper() != hdr_filter.strip().upper():
            print(f"WARNING: --filter says {args.filter_band} but the frames "
                  f"were taken through {hdr_filter}. Using {hdr_filter}; pass "
                  f"--filter {hdr_filter} to silence this, or --force-filter "
                  f"to override the headers.")
            if not getattr(args, "force_filter", False):
                args.filter_band = hdr_filter

    # Focus and guiding problems from N.I.N.A.'s own per-frame records,
    # saved by `night --nina-api`. Catches failure modes that comparison-star
    # flux does not: a guiding glitch or focus drift leaves the ensemble
    # ratio looking plausible while smearing the target out of the aperture.
    if not getattr(args, "no_quality_filter", False):
        from .nina_api import load_history, quality_flags
        lights_dir = Path(args.lights)
        history = load_history(lights_dir, lights_dir.parent)
        if history:
            flags = quality_flags(paths, history)
            matched = sum(1 for p in paths
                          if any(stem in p.stem for stem in history))
            print(f"N.I.N.A. image history covers {matched}/{len(paths)} frames")
            if flags:
                print(f"Dropping {len(flags)} frame(s) on focus or guiding:")
                for p, why in list(flags.items())[:8]:
                    print(f"  {p.name}: {why}")
                if len(flags) > 8:
                    print(f"  … and {len(flags) - 8} more")
                paths = [p for p in paths if p not in flags]

    # A handful of leading frames can lack a WCS (test subs at a different
    # exposure, left in the folder by mistake) without the night being
    # unusable - the per-frame loop below already skips frames it can't
    # place. But every downstream step in this section uses ONE reference
    # frame's header/data (comp-star margin and saturation checks, the
    # search radius), and paths[0] specifically is not guaranteed to be a
    # frame that solved. Scan for the first one that did, rather than
    # trusting the first file in the list.
    ref_path = next((p for p in paths if ph.has_wcs(fits.getheader(p))), None)
    if ref_path is None:
        raise SystemExit(
            "Frames have no usable WCS. ASIAIR solves for pointing but "
            "usually doesn't write a WCS into the subs.\n"
            "  transitphot check --lights <dir>     # confirm\n"
            f"  transitphot solve --lights <dir> --ra {args.ra} "
            f"--dec {args.dec}")
    hdr0 = fits.getheader(ref_path)

    # Comparison stars: query the field, rank, then verify against the data
    print("Querying field for comparison stars…")
    radius = args.radius
    if radius is None:
        radius = ph.field_radius_arcmin(hdr0)
        print(f"Comparison search radius {radius:.1f}' (from the frame's WCS)")
    field = cs.query_field(args.ra, args.dec, radius_arcmin=radius)

    tcol = cs.target_color_from(field, args.ra, args.dec)
    # Rank only stars that land on the sensor. The search radius is the
    # frame's half-diagonal, so on a small or elongated field most of that
    # circle is off-chip.
    field, n_off = ph.sources_in_frame(hdr0, field)
    if n_off:
        print(f"{n_off} catalog star(s) in the search radius fall outside the "
              f"frame; ranking the {len(field)} that don't")
    if len(field) < 2 and n_off:
        # Every (or all but one) catalog star near the target landed outside
        # the frame on its own WCS. "Widen --radius" (the generic no-comps
        # message below) can't fix this — the search radius is already wide
        # enough to have found n_off candidates. The real cause is almost
        # always that the frame's WCS doesn't actually point where --ra/--dec
        # says it should: a stale solve, a solved-to-the-wrong-field frame,
        # or coordinates left over from a previous target.
        raise SystemExit(
            f"{n_off} catalog star(s) were found near RA {args.ra} / "
            f"Dec {args.dec}, but none of them land inside this frame "
            f"according to its own WCS — the frame most likely isn't "
            f"actually pointed where --ra/--dec says.\n"
            f"  transitphot check --lights <dir>     # compare the "
            f"solved pointing against --ra/--dec\n"
            f"Re-solve if the pointing is stale or wrong, or confirm "
            f"--ra/--dec belongs to this target and not a previous one.")
    if tcol is not None:
        print(f"Target color BP-RP {tcol:.2f} (Gaia) — matching comparisons to it")
    else:
        print("Target color unavailable from Gaia; comparisons matched on "
              "magnitude only")

    variables = cs.query_vsx(args.ra, args.dec, radius)
    if variables is None:
        print("VSX unreachable — screening variables with Gaia's flag only")
    else:
        print(f"VSX lists {len(variables[1])} known variable(s) in the field")

    rejected: list = []
    # Rank a wider pool than we need, then let the data choose. Catalog
    # properties predict which stars SHOULD be stable; only the frames show
    # which ones ARE. On KELT-16 b, stars scoring better on magnitude and
    # color matching measured three times noisier than the ones they
    # displaced, and the fitted mid-time moved 17 minutes as a result.
    pool_n = args.pool if args.pool else max(args.n_comps * 4,
                                             args.n_comps + 15)
    comps = cs.select(args.ra, args.dec, args.target_mag, field,
                      n=pool_n, filter_band=args.filter_band,
                      target_color=tcol, variables=variables,
                      rejected=rejected)
    if rejected:
        print(f"Rejected {len(rejected)} candidate(s) as variable:")
        for mag, sep, why in sorted(rejected, key=lambda r: r[1])[:8]:
            print(f"  G={mag:.2f}  {sep:.1f}' away  — {why}")

    # Bright targets have few equals nearby, so the default magnitude window
    # can come up short. Widen it rather than failing — a comparison one or
    # two magnitudes off is far better than not measuring at all.
    for wider in (2.5, 3.5):
        if len(comps) >= 3:
            break
        comps = cs.select(args.ra, args.dec, args.target_mag, field,
                          n=pool_n, filter_band=args.filter_band,
                          target_color=tcol, variables=variables,
                          mag_tolerance=wider)
        if len(comps) >= 2:
            print(f"Widened the magnitude window to +/-{wider:g} mag to find "
                  f"{len(comps)} comparison stars")
    if not comps:
        raise SystemExit("No suitable comparison stars found — widen --radius "
                         "or relax the magnitude tolerance.")
    print("Comparison stars selected:")
    for c in comps:
        print(f"  G={c.mag:.2f}  score {c.score}  ({'; '.join(c.reasons)})")

    # One aperture for the whole session — see photometry.session_fwhm.
    def _target_xy(hdr):
        try:
            return ph.sky_to_pixel(hdr, args.ra, args.dec)
        except Exception:                            # noqa: BLE001
            return None

    exposure_s = args.exposure if args.exposure else ph.session_exposure(paths)
    if exposure_s:
        print(f"Exposure {exposure_s:g}s per frame")
    else:
        print("WARNING: could not determine the exposure time from the FITS "
              "headers or filenames. Pass --exposure if you need it in the "
              "AAVSO report.")

    def _comp_xy(hdr):
        out = []
        for c in comps[:4]:
            try:
                out.append(ph.sky_to_pixel(hdr, c.ra_deg, c.dec_deg))
            except Exception:                            # noqa: BLE001
                continue
        return out

    if args.fwhm:
        fwhm = fwhm_max = args.fwhm
    else:
        fwhm, fwhm_max, blurred = ph.session_fwhm(
            paths, _target_xy, report=True, others_fn=_comp_xy)
        if blurred:
            _drop = set(blurred)
            paths = [p for p in paths if p not in _drop]
    if not args.fwhm and not (1.5 <= fwhm <= 12.0):
        print(f"WARNING: measured session FWHM {fwhm:.1f} px is outside the "
              f"usual 2-8 px range. Check the finder chart; override with "
              f"--fwhm <px> if it looks wrong.")

    # Try a ladder of apertures and let the data pick. For a faint,
    # background-limited target the best aperture is near 1x FWHM — every
    # extra pixel adds sky noise without adding much star. For a bright one
    # a wider aperture wins. Guessing a single multiple gets this wrong.
    if args.aperture_scale:
        scales = [args.aperture_scale]
    else:
        top = args.max_aperture_scale
        # The final choice may not go below 1.3x the worst FWHM, so the
        # ladder has to reach well past that, or the floor leaves one rung
        # to "choose" from. On TOI-2578 b focus drifted until the worst star
        # was 19 px against a 10.7 px session value: the floor (25 px) sat
        # just under the top rung (27.8 px), which was taken by default
        # while the scan was still improving there.
        need = 2.0 * fwhm_max / fwhm if fwhm > 0 else top
        if need > top:
            print(f"Worst FWHM is {fwhm_max / fwhm:.1f}x the session value; "
                  f"extending the aperture ladder to {need:.1f}x")
            top = need
        scales = [round(0.7 * (top / 0.7) ** (i / 6), 2) for i in range(7)]
    RADII = [sc * fwhm for sc in scales]
    # Keep the sky annulus clear of the widest aperture.
    R_IN = max(3.5 * fwhm, 1.25 * RADII[-1])
    R_OUT = max(6.0 * fwhm, R_IN + 2.5 * fwhm)
    print(f"Session FWHM {fwhm:.2f} px (worst sampled {fwhm_max:.2f} px) | "
          f"trying apertures "
          + ", ".join(f"{r:.1f}" for r in RADII)
          + f" px | sky annulus {R_IN:.1f}-{R_OUT:.1f} px")

    # Comparison stars can be selected inside the search radius but still
    # fall off the sensor: the radius is a half-diagonal, while a star near
    # the short axis has far less room. Check once on the reference frame and
    # drop those, rather than failing every frame because one comparison is
    # permanently absent.
    try:
        _hdr = hdr0
        _data = fits.getdata(ref_path)
        _h, _w = _data.shape
        _ceiling, _ceil_how = ph.saturation_ceiling(args.lights, _hdr)
        if _ceiling is not None:
            print(f"Saturation level from {_ceil_how}")
            _sat_how = "at or near saturation"
        else:
            print("Saturation level unknown (no masters, SATURATE keyword "
                  "or raw frames); judging saturation by star shape")
            _sat_how = "flat-topped core"
        # Checking the reference frame alone is not enough: after a meridian
        # flip the mount re-centers, and the field can shift by many
        # arcminutes. On Qatar-4 b the post-flip pointing moved ~9' north and
        # every comparison the ensemble chose fell off the sensor for the
        # whole second half — their summed flux collapsed, the transparency
        # cut read that as cloud, and the egress was thrown away. So test
        # each star against every solved frame's own WCS (headers only).
        _wcs_hdrs = []
        for _p in paths:
            try:
                _hh = fits.getheader(_p)
            except Exception:                            # noqa: BLE001
                continue
            if ph.has_wcs(_hh):
                _wcs_hdrs.append(_hh)
        if not _wcs_hdrs:
            _wcs_hdrs = [_hdr]
        # The whole sky annulus has to fit, not just the aperture: a star
        # closer to the edge than R_OUT gets a clipped annulus, so its
        # background comes from a lopsided patch of sky (or none at all).
        # A fixed 60 px used to be enough, but at FWHM ~12 px the annulus
        # reaches ~70 px. A few px extra covers centroid refinement shifts.
        margin = max(60, int(np.ceil(R_OUT)) + 5)

        def _on_sensor_everywhere(c):
            for _hh in _wcs_hdrs:
                w_ = int(_hh.get("NAXIS1", _w)); h_ = int(_hh.get("NAXIS2", _h))
                try:
                    cx, cy = ph.sky_to_pixel(_hh, c.ra_deg, c.dec_deg)
                except Exception:                        # noqa: BLE001
                    return False
                if not (margin <= cx <= w_ - margin and margin <= cy <= h_ - margin):
                    return False
            return True

        keep_comps, off, sat = [], [], []
        for c in comps:
            if not _on_sensor_everywhere(c):
                off.append(c); continue
            cx, cy = ph.sky_to_pixel(_hdr, c.ra_deg, c.dec_deg)
            if ph.looks_saturated(_data, (cx, cy), ceiling=_ceiling,
                                  fwhm=fwhm):
                sat.append(c); continue
            keep_comps.append(c)
        if off:
            print(f"Dropping {len(off)} comparison star(s) that fall outside "
                  f"the frame in at least one pointing ({', '.join(f'G={c.mag:.2f} at {c.sep_arcmin:.1f}' + chr(39) for c in off)})")
        if sat:
            # Caught before spending a measurement pass on them, not after:
            # see looks_saturated's docstring for the HAT-P-53 b case this
            # closes — brighter-is-better comp selection nominating stars
            # bright enough to clip, discovered only by their individual
            # scatter once the whole session had already been measured.
            print(f"Dropping {len(sat)} comparison star(s) that look "
                  f"saturated in the reference frame ({_sat_how}): "
                  + ', '.join(f"G={c.mag:.2f} at {c.sep_arcmin:.1f}'" for c in sat))
        comps = keep_comps
        if len(comps) < 2:
            raise SystemExit(
                "Fewer than two comparison stars fall inside the frame. "
                "Reduce --radius, or check that the field is as expected.")
        _txy = _target_xy(_hdr)
        if _txy is not None and ph.looks_saturated(_data, _txy,
                                                   ceiling=_ceiling, fwhm=fwhm):
            print(f"WARNING: the target itself looks saturated ({_sat_how}) "
                  f"in the reference frame — results will likely read "
                  f"the depth shallow. Shorter exposures would help.")
    except SystemExit:
        raise
    except Exception as exc:                             # noqa: BLE001
        print(f"  (could not pre-check comparison positions: {exc})")

    times, tflux, cflux = [], [], []
    ref_snapshot = None          # (data, header, positions, aperture radii)
    n_rejected = n_done = 0
    n_unsolved = 0
    piers = []                   # PIERSIDE per measured frame, if recorded
    for p, data, hdr in ph.iter_frames(paths):
        # An unsolved frame's degenerate WCS maps every star to a pixel near
        # the corner; measuring there is noise, not a stale-but-close guess.
        if not ph.has_wcs(hdr):
            n_unsolved += 1
            continue
        try:
            tx, ty = ph.sky_to_pixel(hdr, args.ra, args.dec)
            positions = [(tx, ty)] + [ph.sky_to_pixel(hdr, c.ra_deg, c.dec_deg)
                                      for c in comps]
        except Exception:
            raise SystemExit(
                "Frames have no usable WCS. ASIAIR solves for pointing but "
                "usually doesn't write a WCS into the subs.\n"
                "  transitphot check --lights <dir>     # confirm\n"
                f"  transitphot solve --lights <dir> --ra {args.ra} "
                f"--dec {args.dec}")

        # Refine each catalog position onto the actual star. A frame where
        # the target or a comparison isn't detectable has a bad WCS (stale
        # solutions around a meridian flip are the usual cause) or was lost
        # to cloud — measuring it would inject a wild flux ratio.
        refined, oks = [], []
        for xy in positions:
            rx, ry, ok = ph.refine_position(data, xy)
            refined.append((rx, ry))
            oks.append(ok)
        # The target must be there; a comparison that is momentarily lost
        # (cloud, a cosmic ray, drifting near an edge) costs that star for
        # this frame, not the whole frame.
        if not oks[0] or sum(oks[1:]) < 2:
            n_rejected += 1
            continue
        positions = refined

        if ref_snapshot is None:
            ref_snapshot = (data, hdr, positions, (RADII[len(RADII)//2], R_IN, R_OUT))
        flux = ph.measure(data, positions, r_ap=RADII, r_in=R_IN, r_out=R_OUT)
        times.append(ph.frame_time(hdr))
        piers.append(pier_side(hdr))
        tflux.append(flux[:, 0])           # (n_radii,)
        cflux.append(flux[:, 1:])          # (n_radii, n_comps)
        n_done += 1
        if n_done % 25 == 0:
            print(f"  measured {n_done}/{len(paths)} frames")

    # When the mount actually flipped, from the frames themselves. The
    # computed meridian crossing is only when it COULD flip: mounts wait out
    # the current exposure and often a few minutes' grace past the meridian.
    # On Qatar-4 b the crossing landed 7 min before the last pre-flip frame,
    # so four West-side frames were modelled as post-flip and diluted the
    # step. PIERSIDE is exact; the midpoint of the gap between the last frame
    # on one side and the first on the other is the flip.
    flip_jd_hdr = None
    for i in range(1, len(piers)):
        a, b = piers[i - 1], piers[i]
        if a and b and a != b:
            flip_jd_hdr = 0.5 * (times[i - 1] + times[i])
            print(f"Meridian flip from the pier-side headers: {a} -> {b} "
                  f"between frames at JD {times[i-1]:.5f} and {times[i]:.5f}")
            break
    # Equally, if every frame records the SAME pier side, the mount did not
    # flip — even if the target crossed the meridian (a mount set to track
    # past it, or a field that culminated during the run). Falling back to
    # the computed crossing there invents a step that never happened: WASP-10
    # b was fitted with one, from frames that were all East.
    no_flip_hdr = (flip_jd_hdr is None and len(piers) > 0
                   and all(piers) and len(set(piers)) == 1)
    if no_flip_hdr:
        print(f"No meridian flip: every frame is pier side {piers[0]}")
    if n_unsolved:
        print(f"Skipped {n_unsolved} frame(s) with no plate solution")
        if n_unsolved == len(paths):
            raise SystemExit(
                "Frames have no usable WCS. ASIAIR solves for pointing but "
                "usually doesn't write a WCS into the subs.\n"
                "  transitphot check --lights <dir>     # confirm\n"
                f"  transitphot solve --lights <dir> --ra {args.ra} "
                f"--dec {args.dec}")
    if not times:
        raise SystemExit(
            f"No frames could be measured — the target was not detectable at "
            f"RA {args.ra}, Dec {args.dec} in any of the {len(paths)} frames.\n"
            f"  {n_rejected} frame(s) rejected at the centroid check.\n"
            f"The usual cause is coordinates that don't match the data: check "
            f"that --ra/--dec belong to the target in this folder, not a "
            f"previous run's target. Open the finder chart from an earlier "
            f"successful run to compare, or plate-solve one frame and inspect "
            f"where it points."
        )

    tflux = np.array(tflux)                          # (n_frames, n_radii)
    cflux = np.array(cflux)                          # (n_frames, n_radii, n_comps)

    # Pick the aperture that minimizes median comparison-star scatter. The
    # comparisons are (presumed) constant stars, so whichever aperture makes
    # them most stable is the one measuring flux best — and choosing on the
    # comparisons rather than the target avoids biasing the transit itself.
    # Predicted mid-time from the archive ephemeris, for whichever transit
    # this session actually covers.
    if args.epoch_bjd and args.period_days and not args.predicted_mid:
        center = float(np.median(times))
        n = round((center - args.epoch_bjd) / args.period_days)
        args.predicted_mid = args.epoch_bjd + n * args.period_days
        args.pred_system = "bjd_tdb"
        print(f"Predicted mid-transit from ephemeris (epoch + {n} x period): "
              f"{args.predicted_mid:.5f} BJD_TDB")

    # the flip time, so the scan can allow for the step rather than count
    # it as noise
    flip_for_scan = None

    # timestamps for the scan's out-of-transit window
    from .timing import jd_utc_to_bjd_tdb as _to_bjd
    try:
        bjd_all = _to_bjd(np.asarray(times), args.ra, args.dec,
                          args.lat, args.lon, args.elevation)
    except Exception:                                # noqa: BLE001
        bjd_all = np.asarray(times)

    if flip_jd_hdr is not None or no_flip_hdr or (
            args.lat is not None and args.lon is not None):
        try:
            from .timing import meridian_crossing as _mc
            _m = (flip_jd_hdr if flip_jd_hdr is not None
                  else None if no_flip_hdr
                  else _mc(times, args.ra, args.lat, args.lon))
            if _m is not None:
                flip_for_scan = float(_to_bjd(
                    np.array([_m]), args.ra, args.dec,
                    args.lat, args.lon, args.elevation)[0])
        except Exception:                                # noqa: BLE001
            pass

    # Needed below regardless of how many apertures are tried: with a single
    # forced --aperture-scale the scan block is skipped entirely, but oot is
    # still used afterward to choose the comparison ensemble.
    oot = None
    if args.predicted_mid and args.duration_hours:
        half = args.duration_hours / 48.0
        oot = np.abs(bjd_all - args.predicted_mid) > half * 1.15
        if oot.sum() < 15:
            oot = None

    if len(RADII) > 1:
        # Score each aperture on the thing we actually measure: the scatter
        # of the target's differential light curve outside transit.
        # Comparison-star scatter alone keeps falling as the aperture grows,
        # because a wider circle averages over more pixels — but that says
        # nothing about the target, and on real data the wider aperture has
        # produced a WORSE fit while looking better by that metric.
        print("Aperture scan"
              + (" (target scatter outside transit):" if oot is not None
                 else " (median comparison-star scatter):"))

        meds = []
        for i, r in enumerate(RADII):
            sc = cs.stability_report(cflux[:, i, :].T)
            good = np.sort(sc[np.isfinite(sc)])[:args.n_comps]
            comp_med = float(np.median(good)) if good.size else float("nan")

            if oot is not None:
                w = ph.weights_from_scatter(sc)
                ens = np.nansum(cflux[:, i, :].T * w[:, None], axis=0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    rel = tflux[:, i] / ens
                # Measure scatter ABOUT a baseline, not around a constant.
                # A drift across the session, and especially the step at a
                # meridian flip, are not noise — and a wide aperture averages
                # over enough sensor to wash the step out, which made it look
                # quieter here while fitting the transit worse.
                tt = bjd_all[oot]
                rel = rel[oot]
                ok = np.isfinite(rel) & np.isfinite(tt)
                tt, rel = tt[ok], rel[ok]
                if rel.size >= 10:
                    cols = [np.ones_like(tt), tt - np.mean(tt)]
                    if flip_for_scan is not None:
                        step = (tt > flip_for_scan).astype(float)
                        if 3 <= step.sum() <= len(tt) - 3:
                            cols.append(step)
                    A = np.vstack(cols).T
                    try:
                        coef, *_ = np.linalg.lstsq(A, rel, rcond=None)
                        resid = rel - A @ coef
                    except np.linalg.LinAlgError:
                        resid = rel - np.median(rel)
                    m = np.median(rel)
                    score = 1.4826 * np.median(np.abs(resid)) / m * 1e6
                else:
                    score = comp_med
            else:
                score = comp_med
            meds.append(score)
            print(f"  {r:5.1f} px  {score:8.0f} ppm")

        meds = np.asarray(meds, dtype=float)
        finite = np.isfinite(meds)

        # Scatter alone isn't the whole story: a small aperture can score
        # well on point-to-point noise while being too tight to fully
        # contain the night's WORST seeing. When that happens, a target
        # whose PSF narrows faster than a comparison's recovers more flux
        # as the night goes on than the comparison does, and the mismatch
        # doesn't cancel — it reads as a slow brightening that can distort
        # a transit's measured depth. A radius exactly equal to the worst
        # FWHM isn't enough margin — on WASP-10 b, fitted depth kept
        # improving (and residual RMS kept falling) all the way out past
        # that bare floor before leveling off, so use the same 1.3x safety
        # factor this module already reaches for elsewhere (the NOTE a few
        # lines down). Only fall back to the full ladder if every candidate
        # is too small for that to be possible (the ladder itself needs
        # widening, not this aperture).
        radii_arr = np.asarray(RADII, dtype=float)
        fwhm_floor = 1.3 * fwhm_max
        safe = finite & (radii_arr >= fwhm_floor)
        if not safe.any():
            print(f"  NOTE: every candidate aperture is narrower than "
                  f"1.3x the session's worst FWHM ({fwhm_floor:.1f} px); "
                  f"none can safely contain it. Re-run with "
                  f"--max-aperture-scale {fwhm_floor / fwhm:.1f} or larger.")
            safe = finite
        best_i = int(np.nanargmin(np.where(safe, meds, np.inf)))

        # Prefer the smallest aperture within a few percent of the best: the
        # extra area of a wider one is mostly sky, and a large circle is more
        # exposed to neighbors, gradients and flat-field error.
        TOL = 0.05
        within = np.flatnonzero(safe & (meds <= meds[best_i] * (1.0 + TOL)))
        if within.size and int(within[0]) != best_i:
            print(f"  {RADII[int(within[0])]:.1f} px is within {TOL:.0%} of the "
                  f"minimum at {RADII[best_i]:.1f} px; taking the smaller one.")
            best_i = int(within[0])

        # A minimum at the edge of the ladder is only worth reporting when
        # the scan is still improving materially there.
        if best_i == len(RADII) - 1 and meds[-1] < meds[-2] * (1.0 - TOL):
            print(f"  NOTE: the best aperture is the largest tried and still "
                  f"improving — re-run with --max-aperture-scale "
                  f"{RADII[-1] / fwhm * 1.3:.1f} or larger.")
        elif best_i == 0 and len(meds) > 1 and meds[0] < meds[1] * (1.0 - TOL):
            print("  NOTE: the best aperture is the smallest tried; the "
                  "optimum may be narrower still.")
        print(f"  -> using {RADII[best_i]:.1f} px")
    else:
        best_i = 0
    tflux = tflux[:, best_i]
    cflux = cflux[:, best_i, :].T                    # (n_comps, n_frames)

    # Differential scatter measures each star against the ensemble of the
    # others, so one catastrophic member poisons the reference for all of
    # them. With a candidate pool that is twice the size we need, that is a
    # real risk: on TOI-3629 b two runaway candidates (840,000 and 1,440,000
    # ppm) inflated every other star from ~4,000 ppm to ~40,000, and the
    # weighting then handed one star the entire ensemble.
    #
    # So trim the obviously broken members first, judged on their own flux
    # variation rather than against each other, and only then measure
    # stability among the survivors.
    def _own_scatter(f):
        f = np.asarray(f, dtype=float)
        out = np.full(f.shape[0], np.nan)
        for i in range(f.shape[0]):
            v = f[i][np.isfinite(f[i])]
            if v.size >= 5 and np.median(v) > 0:
                out[i] = 1.4826 * np.median(np.abs(v - np.median(v))) \
                    / np.median(v) * 1e6
        return out

    own = _own_scatter(cflux)
    finite_own = own[np.isfinite(own)]
    if finite_own.size >= 3 and len(comps) > args.n_comps:
        limit = max(5.0 * np.median(finite_own), 50000.0)
        broken = np.flatnonzero(~np.isfinite(own) | (own > limit))
        if broken.size and len(comps) - broken.size >= args.n_comps:
            print(f"Discarding {broken.size} candidate(s) whose own flux is "
                  f"wildly unstable (>{limit:.0f} ppm):")
            for i in broken:
                print(f"  G={comps[i].mag:.2f}  {own[i]:,.0f} ppm")
            survive = np.setdiff1d(np.arange(len(comps)), broken)
            comps = [comps[i] for i in survive]
            cflux = cflux[survive, :]
            pool_map = survive
        else:
            pool_map = np.arange(len(comps))
    else:
        pool_map = np.arange(len(comps))

    scatter_ppm = cs.stability_report(cflux)
    kept_idx = None

    # Choose the SET that produces the cleanest curve, not the stars that
    # look steadiest individually. Comparison stars share systematics, so
    # the best combination is not simply the best members.
    if len(comps) > args.n_comps and oot is not None:
        # tflux and cflux have already been reduced to the chosen aperture
        sel = cs.choose_ensemble(tflux, cflux, oot,
                                 max_n=max(args.n_comps, 3))
        if len(sel) >= 3:
            dropped = [c for i, c in enumerate(comps) if i not in sel]
            if dropped:
                print(f"Set aside {len(dropped)} candidate(s) the ensemble "
                      f"search did not want")
            kept_idx = [int(pool_map[i]) for i in sel]
            comps = [comps[i] for i in sel]
            cflux = cflux[sel, :]
            # Re-score among the stars actually used: the pool's numbers were
            # measured against candidates the search just set aside, and these
            # set the ensemble weights below.
            scatter_ppm = cs.stability_report(cflux)
    elif len(comps) > args.n_comps:
        order = np.argsort(np.where(np.isfinite(scatter_ppm),
                                    scatter_ppm, np.inf))
        chosen = np.sort(order[:args.n_comps])
        print(f"Measured {len(comps)} candidates; keeping the "
              f"{args.n_comps} steadiest")
        kept_idx = [int(pool_map[i]) for i in chosen]
        comps = [comps[i] for i in chosen]
        cflux = cflux[chosen, :]
        scatter_ppm = cs.stability_report(cflux)

    keep = cs.check_stability(cflux)
    print("Comparison star stability (differential scatter):")
    for c, sc, k in zip(comps, scatter_ppm, keep):
        mark = "kept   " if k else "dropped"
        print(f"  {mark} G={c.mag:.2f}  {sc:7.0f} ppm")
    if keep.sum() == 0:
        raise SystemExit(
            "No usable comparison stars. This is rare — clouds alone should "
            "not cause it, since transparency is common-mode and divides "
            "out. Check the finder chart for aperture placement.")
    if n_rejected:
        print(f"Rejected {n_rejected} frame(s): target or a comparison star "
              f"was not detectable at its expected position "
              f"(stale WCS, cloud, or off-sensor)")
    # Weight by 1/scatter^2 rather than hard-dropping: a noisy comparison
    # still carries real transparency information, and shrinking the ensemble
    # raises its own shot noise. Only catastrophically bad stars (>3x the
    # best star's scatter) are vetoed outright.
    weights = ph.weights_from_scatter(scatter_ppm)
    finite = np.isfinite(scatter_ppm)
    if finite.any():
        best = float(np.nanmin(scatter_ppm[finite]))
        veto = finite & (scatter_ppm > 3 * best)
        weights[veto] = 0.0
        if veto.any():
            print(f"Vetoed {int(veto.sum())} comparison star(s) with scatter "
                  f">3x the best")
    tot = weights.sum()
    if tot > 0:
        print("Ensemble weights: " + ", ".join(
            f"G={c.mag:.2f} {100*w/tot:.0f}%" for c, w in zip(comps, weights)))

    # Color-dependent extinction: measured from the comparisons' own mutual
    # trends (they don't transit, so any airmass-correlated drift in their
    # colors is the atmosphere, not astrophysics), then applied to the
    # target using its own color offset from the ensemble. This has to be
    # derived here, before comps/weights change further, but is applied
    # later once the final airmass series (matching the frames that survive
    # to the fit) is available.
    k_color = delta_color = None
    colors = np.array([c.color if c.color is not None else np.nan for c in comps])
    if args.lat is not None and args.lon is not None:
        from .airmass import airmass_series as _air_for_color
        air_cc = _air_for_color(np.asarray(times, dtype=float), args.ra, args.dec,
                                args.lat, args.lon, args.elevation)
        k_color = cs.color_extinction_coefficient(cflux, colors, air_cc,
                                                  say=print)
        ok_c = np.isfinite(colors) & (weights > 0)
        if k_color is not None and tcol is not None and ok_c.any():
            ens_color = float(np.sum(colors[ok_c] * weights[ok_c])
                              / np.sum(weights[ok_c]))
            delta_color = tcol - ens_color
            print(f"Color-dependent extinction: k''={k_color:+.4f} mag/airmass "
                  f"per BP-RP unit; target is {delta_color:+.2f} redder than "
                  f"the ensemble")
        else:
            k_color = None

    # Drop cloud-hit frames before building the curve: they carry a fraction
    # of the photons and dominate the noise budget.
    tmask, transp = ph.transparency_mask(cflux, min_fraction=args.min_transparency)
    if (~tmask).any():
        print(f"Dropping {int((~tmask).sum())} frame(s) below "
              f"{args.min_transparency:.0%} transparency (cloud)")
        tflux, cflux = tflux[tmask], cflux[:, tmask]
        times = list(np.asarray(times, float)[tmask])

    norm, err = ph.differential_curve(tflux, cflux, weights=weights)

    times = np.array(times, dtype=float)
    if args.trim_start or args.trim_end:
        t0, t1 = times.min(), times.max()
        keep_t = np.ones(len(times), bool)
        if args.trim_start:
            keep_t &= times >= t0 + args.trim_start / 1440.0
        if args.trim_end:
            keep_t &= times <= t1 - args.trim_end / 1440.0
        print(f"Trimmed {int((~keep_t).sum())} point(s) from the session ends")
        times, norm, err = times[keep_t], norm[keep_t], err[keep_t]

    # Windows the observer has judged bad from the plot (post-flip settling,
    # a passing cloud the transparency cut let through). Given in BJD_TDB
    # because that is the plot's axis; on TOI-4012.01 five frames just after
    # a mid-transit flip dipped to 0.92 and pulled the limb-darkened fit 37
    # min late, and there was no way to drop them short of editing the CSV.
    if args.exclude_bjd:
        from .timing import jd_utc_to_bjd_tdb as _to_bjd
        t_bjd = _to_bjd(times, args.ra, args.dec,
                        args.lat, args.lon, args.elevation)
        keep_x = np.ones(len(times), bool)
        for lo, hi in args.exclude_bjd:
            lo, hi = min(lo, hi), max(lo, hi)
            if lo < 2400000:
                raise SystemExit(
                    f"--exclude-bjd {lo} {hi}: give full BJD_TDB values "
                    f"(e.g. 2461405.5646), not the plot's offset axis")
            hit = (t_bjd >= lo) & (t_bjd <= hi)
            print(f"Excluding {int(hit.sum())} point(s) in BJD_TDB "
                  f"{lo:.5f}-{hi:.5f}")
            keep_x &= ~hit
        times, norm, err = times[keep_x], norm[keep_x], err[keep_x]

    good = ph.clean_curve(times, norm)
    if good.sum() < len(good):
        print(f"Clipped {len(good) - good.sum()} outlier point(s) from the curve")
    times, norm, err = times[good], norm[good], err[good]

    # Normalize against out-of-transit points when the window is known
    if args.predicted_mid and args.duration_hours:
        norm = ph.normalize_out_of_transit(
            times, norm, args.predicted_mid, args.duration_hours / 24.0)

    out = Path(args.out)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["jd_utc", "rel_flux", "rel_flux_err"])
        for t, fl, e in zip(times, norm, err):
            w.writerow([f"{t:.6f}", f"{fl:.6f}", f"{e:.6f}"])
    # Point-to-point scatter: frame-to-frame noise, which the transit dip and
    # slow trends barely touch. The plain standard deviation of the whole
    # curve used to be printed here, and it counts the transit itself as
    # noise — 9,120 ppm on a TOI-3629 b night whose fitted residual RMS was
    # 4,377 ppm.
    p2p = (np.nanstd(np.diff(norm)) / np.sqrt(2) * 1e6
           if len(norm) > 2 else float("nan"))
    print(f"Wrote {out} — {len(times)} points, point-to-point scatter "
          f"{p2p:.0f} ppm per frame")
    print("Compare that scatter against the precision TransitPlanner predicted; "
          "a large gap means the model needs calibrating for your setup.")

    # --- validation artifacts: see exactly what was measured ---
    if ref_snapshot is not None:
      # Everything below is diagnostic. The measurement is already written;
      # losing it because a PNG failed to save would be absurd, so failures
      # here warn and move on.
      try:
          from .annotate import (make_finder_chart, write_region_file,
                                 save_reference_frame)
          rdata, rhdr, rpos, (r_ap, r_in, r_out) = ref_snapshot
          # rpos was captured for the full candidate pool; comps has since
          # been cut to the steadiest few, so keep only their positions.
          comp_pos = rpos[1:]
          if kept_idx is not None and len(comp_pos) > len(comps):
              comp_pos = [comp_pos[i] for i in kept_idx if i < len(comp_pos)]
          comp_pos = comp_pos[:len(comps)]
          labels = [f"C{i+1} G={c.mag:.1f}" for i, c in enumerate(comps)]
          base = Path(args.out).with_suffix("")
          chart = make_finder_chart(rdata, rpos[0], comp_pos, r_ap, r_in, r_out,
                                    out=base.with_name(base.name + "_finder.png"),
                                    comp_labels=labels,
                                    title=f"Aperture placement — RA {args.ra} Dec {args.dec}")
          reg = write_region_file(base.with_name(base.name + "_apertures.reg"),
                                  rpos[0], comp_pos, r_ap, r_in, r_out,
                                  comp_labels=[f"C{i+1}" for i in range(len(comps))])
          ref = save_reference_frame(rdata, rhdr,
                                     base.with_name(base.name + "_reference.fits"))
          print(f"Validation: {chart.name} (green=target, red=comparisons)")
          print(f"            {reg.name} + {ref.name} — load the .reg over the "
                f"FITS in DS9 or AstroImageJ to check placement at full resolution")
      except Exception as exc:                          # noqa: BLE001
        print(f"WARNING: could not write validation artifacts "
              f"({type(exc).__name__}: {exc}). "
              f"The light curve, fit and AAVSO report are unaffected.")


    # --- BJD_TDB ---
    # Always converted. Without a site this used to leave the times in
    # JD(UTC) while every later line, the plot and the AIJ hand-off still
    # called them BJD_TDB, and the O-C mixed the two: on a TOI-3629 b run
    # that put the result 7.3 min early. The site matters by 21 ms at most.
    from .timing import jd_utc_to_bjd_tdb
    has_site = args.lat is not None and args.lon is not None
    bjd = jd_utc_to_bjd_tdb(times, args.ra, args.dec,
                            args.lat, args.lon, args.elevation)
    shift = (bjd - times).mean() * 24 * 60
    print(f"Converted to BJD_TDB (barycentric shift {shift:+.2f} min)")
    if not has_site:
        print("NOTE: no --lat/--lon, so BJD_TDB is computed for Earth's "
              "center (within 0.02 s of your site's). Airmass detrending "
              "needs the site and is skipped; pass --lat/--lon for it.")

    # --- fit ---
    res = ld_result = air = flip_bjd = None
    if args.fit:
        from .fitting import fit as fit_transit, o_minus_c_minutes

        # Airmass detrending: every session so far has shown a U-shaped
        # baseline from differential extinction. Fitting it explicitly stops
        # the transit parameters from absorbing it.
        air = None
        if args.detrend_airmass and args.lat is not None and args.lon is not None:
            from .airmass import airmass_series, describe
            air = airmass_series(times, args.ra, args.dec,
                                 args.lat, args.lon, args.elevation)
            print(f"  detrending against {describe(air)}")
            if k_color is not None and delta_color is not None:
                # norm is literally target/ensemble, so the color-extinction
                # contamination already in it has the same exp(k*dcolor*dair)
                # form the comparisons' own trends were regressed against —
                # divide it back out before the transit model ever sees it.
                correction = np.exp(-k_color * delta_color
                                    * (air - np.nanmedian(air)))
                norm = norm * correction
                print(f"  removed an estimated {(np.nanmax(correction) - np.nanmin(correction)) * 1e6:.0f} ppm "
                      f"color-extinction swing from the curve")
        elif args.detrend_airmass:
            print("  airmass detrending needs --lat/--lon; skipped")

        # The PIERSIDE flip needs no site; only the computed meridian
        # crossing (the fallback when headers don't record the pier side)
        # does. Requiring a site for both silently dropped a flip that the
        # headers had pinned exactly.
        flip_bjd = None
        mj = flip_jd_hdr
        if mj is None and not no_flip_hdr and has_site:
            from .timing import meridian_crossing
            mj = meridian_crossing(times, args.ra, args.lat, args.lon)
        if mj is not None:
            flip_bjd = float(jd_utc_to_bjd_tdb(
                np.array([mj]), args.ra, args.dec,
                args.lat, args.lon, args.elevation)[0])

        res = fit_transit(
            bjd, norm, err,
            fix_duration=args.fix_duration,
            airmass=air, flip_bjd=flip_bjd,
            expected_mid=args.predicted_mid,
            expected_duration_hours=args.duration_hours,
            expected_depth=(args.depth_ppm / 1e6) if args.depth_ppm else None,
        )
        print("")
        print(f"  mid-transit  {res.mid_bjd:.5f} BJD_TDB "
              f"(±{res.mid_err_minutes:.1f} min)")
        print(f"  depth        {res.depth_ppm:.0f} ± {res.depth_err*1e6:.0f} ppm")
        print(f"  duration     {res.duration_days*24:.2f} h")
        print(f"  residual RMS {res.rms_ppm:.0f} ppm")
        if getattr(res, "mid_alt_bjd", None) is not None:
            print(f"  WARNING: a second solution at {res.mid_alt_bjd:.5f} BJD_TDB "
                  f"({(res.mid_alt_bjd - res.mid_bjd) * 1440:+.1f} min) fits "
                  "within 1 sigma of the best; the mid-time error has been "
                  "widened to cover both.")
        if getattr(res, "flip_step", 0.0):
            print(f"  meridian flip step {res.flip_step*1e6:+.0f} ppm "
                  f"(field lands on different pixels after the flip)")
        if air is not None:
            if res.baseline_model == "airmass":
                print(f"  baseline     airmass model, k = "
                      f"{res.k_extinction:+.4f} mag/airmass "
                      f"(residual color mismatch with the comparisons)")
            else:
                print("  baseline     polynomial (the airmass model did not "
                      "improve the fit on this night)")
        ld_result = None
        if args.model in ("ld", "both") and args.period_days:
            from . import limbdark as _ld
            # A flip inside the transit (first to fourth contact, plus 15 min
            # either side) lets a free step trade against the transit shape,
            # so hold it at the trapezoid's value, which a hard-fixed
            # duration keeps honest. Outside the transit the step is
            # measured on baseline alone and is safe to fit.
            hold_step = None
            if flip_bjd is not None and getattr(res, "flip_step", 0.0):
                half = res.duration_days / 2 + 15 / 1440
                if abs(flip_bjd - res.mid_bjd) <= half:
                    hold_step = res.flip_step
            try:
                lf = _ld.fit(bjd, norm, err, period=args.period_days,
                             flip_bjd=flip_bjd, flip_step_fixed=hold_step,
                             expected_mid=(args.predicted_mid
                                           or float(np.median(bjd))),
                             expected_depth=(args.depth_ppm / 1e6
                                             if args.depth_ppm else None),
                             expected_duration_hours=args.duration_hours)
                ld_result = lf
                impl = "batman" if _ld.available() else "built-in integrator"
                print(f"\n  limb-darkened fit ({impl}):")
                print(f"    mid-transit  {lf.mid_bjd:.5f} BJD_TDB "
                      f"(±{lf.mid_err_minutes:.1f} min)")
                print(f"    depth        {lf.depth_ppm:.0f} ± "
                      f"{lf.depth_err_ppm:.0f} ppm  [(Rp/Rs)^2, catalog "
                      f"convention]")
                print(f"    central dip  {lf.central_depth_ppm:.0f} ppm  "
                      f"[observed at mid-transit; compare with AstroImageJ]")
                print(f"    Rp/Rs {lf.rp_rs:.4f}  a/Rs {lf.a_rs:.2f}  "
                      f"i {lf.inclination_deg:.2f} deg")
                print(f"    duration     {lf.duration_hours:.2f} h")
                print(f"    residual RMS {lf.rms_ppm:.0f} ppm")
                if lf.flip_step_held:
                    print(f"    flip step    {lf.flip_step*1e6:+.0f} ppm, held at "
                          f"the trapezoid's value (the flip falls during the "
                          f"transit, where a free step trades against its shape)")
                elif lf.flip_step:
                    print(f"    flip step    {lf.flip_step*1e6:+.0f} ppm")
                if (args.duration_hours and np.isfinite(lf.duration_hours)
                        and abs(lf.duration_hours - args.duration_hours)
                        > 0.10 * args.duration_hours):
                    print(f"    WARNING: limb-darkened duration "
                          f"{lf.duration_hours:.2f} h is more than 10% from the "
                          f"catalog {args.duration_hours:.2f} h; its geometry "
                          f"(and so its mid-time) is suspect on this night")
                if args.predicted_mid:
                    print(f"    O-C          "
                          f"{(lf.mid_bjd - args.predicted_mid) * 1440:+.2f} min")
                if args.model == "both":
                    # Which model to believe is a property of the data, not a
                    # rule. Say what the fits actually show and let the
                    # observer judge.
                    notes = []
                    if lf.mid_err_minutes > 3 * max(res.mid_err_minutes, 0.1):
                        notes.append("the limb-darkened mid-time is much less "
                                     "certain — its geometry is probably "
                                     "under-constrained by this series")
                    if args.depth_ppm:
                        exp_rp = (args.depth_ppm / 1e6) ** 0.5
                        if abs(lf.rp_rs - exp_rp) > 0.25 * exp_rp:
                            notes.append(f"fitted Rp/Rs {lf.rp_rs:.3f} is far "
                                         f"from the catalog {exp_rp:.3f} — "
                                         f"treat the limb-darkened result with "
                                         f"caution")
                    better = ("limb-darkened" if lf.rms_ppm < res.rms_ppm
                              else "trapezoid")
                    notes.append(f"lower residual RMS: {better} "
                                 f"({min(lf.rms_ppm, res.rms_ppm):.0f} vs "
                                 f"{max(lf.rms_ppm, res.rms_ppm):.0f} ppm)")
                    for n in notes:
                        print(f"    note: {n}")
            except Exception as exc:                    # noqa: BLE001
                print(f"  limb-darkened fit failed ({exc}); "
                      f"trapezoid values stand")
        elif args.model in ("ld", "both"):
            print("  limb-darkened fit needs --period; skipped")

        if args.predicted_mid:
            pred = args.predicted_mid
            if args.pred_system == "jd_utc":
                from .timing import jd_utc_to_bjd_tdb
                pred = float(jd_utc_to_bjd_tdb(
                    np.array([pred]), args.ra, args.dec,
                    args.lat, args.lon, args.elevation)[0])
                print(f"  prediction converted JD(UTC) -> BJD_TDB "
                      f"({(pred - args.predicted_mid)*24*60:+.2f} min)")
            oc = o_minus_c_minutes(res.mid_bjd, pred)
            print(f"  O-C          {oc:+.2f} min "
                  f"({'late' if oc > 0 else 'early'}) [both BJD_TDB]")

        try:
            from .export import write_lightcurve, write_summary, write_aavso
            meta = {"target_ra_deg": args.ra, "target_dec_deg": args.dec,
                    "n_comparison_stars": int(keep.sum()),
                    "time_system": "BJD_TDB"}
            base = Path(args.out).with_suffix("")
            write_lightcurve(base.with_suffix(".txt"), bjd, norm, err, meta)
            write_summary(base.with_name(base.name + "_summary.json"), res, meta,
                          args.predicted_mid)

            if args.aavso_obscode:
                planet = args.target_name or "unknown"
                star = args.star_name or planet.rstrip().removesuffix(" b")
                from .export import aavso_filter
                # An explicit --aavso-filter wins; otherwise map the imaging
                # filter to a ShortName and carry its description into NOTES,
                # which the format requires whenever the code is "O".
                from .export import AAVSO_FILTERS
                explicit = (args.aavso_filter or "").strip().upper()
                if explicit and explicit not in AAVSO_FILTERS:
                    # "N/A", "L", "Lum"... are not AAVSO ShortNames and the
                    # database rejects or misfiles them. Fall back to mapping
                    # the imaging filter, which gives a valid code (and the
                    # description the format requires for "O").
                    print(f"  WARNING: --aavso-filter {args.aavso_filter!r} is "
                          f"not an AAVSO filter code "
                          f"({', '.join(sorted(AAVSO_FILTERS))}); deriving it "
                          f"from the imaging filter instead")
                    explicit = ""
                if explicit:
                    filt, filt_desc = explicit, ""
                else:
                    filt, filt_desc = aavso_filter(args.filter_band)
                    if filt_desc:
                        print(f"  filter {args.filter_band} -> AAVSO '{filt}' "
                              f"({filt_desc})")
                # Say what the reported (trapezoid) fit actually assumed.
                # Depth is only a starting guess; the mid-time carries a soft
                # Gaussian prior on the ephemeris prediction.
                dur_txt = (f"duration fixed at {args.duration_hours} h"
                           if args.fix_duration and args.duration_hours
                           else "duration free")
                mid_txt = (f"mid-time Gaussian prior 15 min about "
                           f"{args.predicted_mid:.5f}"
                           if args.predicted_mid else "no mid-time prior")
                priors = (f"period {args.period_days} d; {dur_txt}; {mid_txt}; "
                          f"trapezoid model (no limb darkening)")
                results = (f"Tc={res.mid_bjd:.5f} BJD_TDB "
                           f"+/-{res.mid_err_minutes:.1f} min; "
                           f"depth={res.depth_ppm:.0f}+/-{res.depth_err*1e6:.0f} "
                           f"ppm; duration={res.duration_days*24:.2f} h; "
                           f"residual RMS={res.rms_ppm:.0f} ppm")
                notes = ((f"Filter: {filt_desc}. " if filt_desc else "")
                         + f"{len(bjd)} points. Aperture {RADII[best_i]:.1f} px, "
                         f"sky annulus {R_IN:.1f}-{R_OUT:.1f} px, "
                         f"{int(keep.sum())} comparison stars. "
                         f"Reduced with transitphot (CMOS sensor reported as "
                         f"CCD per format).")
                ap = write_aavso(
                    base.with_name(base.name + "_aavso.txt"),
                    bjd, norm, err,
                    obscode=args.aavso_obscode,
                    star_name=star, exoplanet_name=planet,
                    exposure_s=exposure_s,
                    filter_code=filt, binning=args.binning,
                    ra=f"{args.ra:.6f}", dec=f"{args.dec:+.6f}",
                    priors=priors, results=results, notes=notes,
                    airmass=air,
                    meridian_flip=((bjd > flip_bjd).astype(int)
                                   if flip_bjd else None))
                print(f"  wrote {ap.name} (AAVSO Exoplanet Database report)")
            print(f"  wrote {base.with_suffix('.txt').name} and "
                  f"{base.name}_summary.json")

            if args.plot:
                from .plotting import plot_lightcurve
                from .timing import meridian_crossing
                mer = None
                if flip_jd_hdr is not None or has_site:
                    mer_jd = (flip_jd_hdr if flip_jd_hdr is not None
                              else None if no_flip_hdr
                              else meridian_crossing(times, args.ra,
                                                     args.lat, args.lon))
                    if mer_jd is not None:
                        # convert to the same axis the curve is plotted on
                        from .timing import jd_utc_to_bjd_tdb
                        mer = float(jd_utc_to_bjd_tdb(
                            np.array([mer_jd]), args.ra, args.dec,
                            args.lat, args.lon, args.elevation)[0])
                        print(f"  meridian crossing at {mer:.5f} BJD_TDB")
                plot_title = (f"{args.target_name} — RA {args.ra} Dec {args.dec}"
                             if args.target_name else f"RA {args.ra} Dec {args.dec}")
                plot_lightcurve(bjd, norm, err,
                                res if args.model != "ld" else None,
                                title=plot_title,
                                out=Path(args.plot),
                                predicted_mid=(pred if args.predicted_mid else None),
                                duration_days=(args.duration_hours / 24.0
                                               if args.duration_hours else None),
                                meridian_bjd=mer,
                                ld_fit=ld_result, period=args.period_days)
                print(f"  wrote {args.plot}")
        except Exception as exc:                        # noqa: BLE001
            print(f"WARNING: could not write outputs or plot ({exc}).")
            print("The fitted values printed above are still valid.")

    # --- AstroImageJ hand-off: the same stars and apertures, ready to load ---
    try:
        from . import aij
        if flip_bjd is None and flip_jd_hdr is not None:
            from .timing import jd_utc_to_bjd_tdb
            flip_bjd = float(jd_utc_to_bjd_tdb(
                np.array([flip_jd_hdr]), args.ra, args.dec,
                args.lat, args.lon, args.elevation)[0])
        used = [i for i, w in enumerate(weights) if w > 0]
        aij_comps = [comps[i] for i in used]
        base = Path(args.out).with_suffix("")
        radec = aij.write_radec(base.with_name(base.name + "_aij.radec"),
                                args.ra, args.dec, args.target_mag, aij_comps)
        pred_bjd = (pred if args.fit and args.predicted_mid
                    else args.predicted_mid)
        settings = aij.write_settings(
            base.with_name(base.name + "_aij_settings.txt"),
            target=args.target_name or f"RA {args.ra} Dec {args.dec}",
            lights=str(args.lights), radec_name=radec.name,
            ra_deg=args.ra, dec_deg=args.dec, lat=args.lat, lon=args.lon,
            elevation=args.elevation,
            r_ap=RADII[best_i], r_in=R_IN, r_out=R_OUT,
            comps=aij_comps, weights=[weights[i] for i in used],
            n_points=len(times), period=args.period_days,
            duration_h=args.duration_hours, depth_ppm=args.depth_ppm,
            predicted_mid=pred_bjd, flip_bjd=flip_bjd,
            bjd_span=(float(np.min(bjd)), float(np.max(bjd))),
            airmass_used=air is not None, trap=res, ld=ld_result)
        print(f"  wrote {radec.name} + {settings.name} (AstroImageJ hand-off)")
    except Exception as exc:                            # noqa: BLE001
        print(f"WARNING: could not write the AstroImageJ files "
              f"({type(exc).__name__}: {exc}).")

def cmd_sync(args):
    from .sync import copy_new, wait_until_clock, wait_until_idle, _fits_files
    src, dst = Path(args.source), Path(args.dest)
    print(f"Source: {src}")
    print(f"Destination: {dst}")
    if not src.exists():
        raise SystemExit(
            f"Source not reachable: {src}\n"
            f"If this is a network share, check the processing PC can open it "
            f"in Explorer — a share needing credentials will hang rather than "
            f"fail cleanly.")
    found = _fits_files(src)
    print(f"Found {len(found)} FITS file(s) under the source")
    if not found:
        raise SystemExit("Nothing to copy. Check the folder contains .fit/"
                         ".fits/.fts files (subfolders are searched too).")

    if args.start:
        wait_until_clock(args.start)
    if args.after_idle:
        wait_until_idle(src, args.after_idle, poll_s=args.poll)

    copied, skipped = copy_new(src, dst, throttle_s=args.throttle,
                               settle_s=args.settle, dry_run=args.dry_run)
    print(f"Done: {copied} copied, {skipped} skipped -> {dst}")
    if copied and not args.dry_run:
        print("Next: transitphot calibrate --lights <dir> ...")


def cmd_check(args):
    from .solve import inspect_dir
    reports = inspect_dir(Path(args.lights))
    if not reports:
        raise SystemExit(f"No FITS files in {args.lights}")
    ok = [r for r in reports if r.has_wcs]
    bad = [r for r in reports if not r.has_wcs]
    print(f"{len(reports)} frames: {len(ok)} with WCS, {len(bad)} without")
    if ok:
        r = ok[0]
        print(f"  example solved frame points at "
              f"RA {r.ra_deg:.4f}  Dec {r.dec_deg:+.4f}")
    if bad:
        notes = {}
        for r in bad:
            notes[r.note] = notes.get(r.note, 0) + 1
        for note, n in notes.items():
            print(f"  {n} frames: {note}")
        print("\nRun `transitphot solve --lights ... --ra ... --dec ...` "
              "before `transitphot run`.")
    else:
        print("All frames ready for `transitphot run`.")


def cmd_solve(args):
    from .solve import solve_dir
    solved, failed = solve_dir(
        Path(args.lights), args.ra, args.dec, args.radius_deg, args.fov)
    print(f"Done: {solved} solved, {failed} failed")
    if failed:
        print("Failed frames are usually clouded, trailed, or too few stars. "
              "Re-run to retry only the unsolved ones.")


def cmd_serve(args):
    try:
        from .server import serve
    except ImportError as exc:                          # noqa: BLE001
        raise SystemExit(
            f"The web server needs FastAPI and uvicorn ({exc}).\n"
            f'  pip install "transitphot[serve]"') from exc
    serve(host=args.host, port=args.port, use_token=not args.no_token,
          new_token=args.new_token)


def cmd_night(args):
    from .night import run_night
    run_night(args, cmd_sync=cmd_sync, cmd_calibrate=cmd_calibrate,
              cmd_check=cmd_check, cmd_solve=cmd_solve, cmd_run=cmd_run)


def main():
    # Windows defaults stdout to cp1252, which cannot encode the characters
    # used in the reports (Delta, multiplication sign, ellipsis). That is
    # survivable in a console but fatal when output is piped — as it is from
    # the GUI. Force UTF-8 and degrade gracefully if a character still can't
    # be represented, rather than crashing a 20-minute run over a label.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                               # noqa: BLE001
            pass

    p = argparse.ArgumentParser(prog="transitphot",
                                description="Local transit photometry pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="build masters and calibrate lights")
    c.add_argument("--lights", required=True)
    c.add_argument("--bias")
    c.add_argument("--darks")
    c.add_argument("--flats")
    c.add_argument("--rebin-flats", action="store_true", dest="rebin_flats",
                   help="bin flats down in software when they were shot at a "
                        "finer binning than the lights")
    c.add_argument("--out")
    c.set_defaults(func=cmd_calibrate)

    r = sub.add_parser("run", help="align, measure, and extract a light curve")
    r.add_argument("--lights", help="folder of calibrated, plate-solved frames")
    r.add_argument("--ra", type=float, required=True, help="target RA in degrees")
    r.add_argument("--dec", type=float, required=True, help="target Dec in degrees")
    r.add_argument("--target-mag", type=float, required=True)
    r.add_argument("--radius", type=float, default=None,
                   help="comparison search radius in arcmin (default: the "
                        "frame's half-diagonal, read from its WCS)")
    r.add_argument("--force-filter", action="store_true", dest="force_filter",
                   help="trust --filter over the FILTER keyword in the frames")
    r.add_argument("--pool", type=int,
                   help="how many comparison candidates to measure "
                        "before choosing an ensemble (default ~20)")
    r.add_argument("--n-comps", type=int, default=5)
    r.add_argument("--filter", dest="filter_band",
                   help="filter used (R, L, V...) — relaxes the color match "
                        "criterion for narrower bands")
    r.add_argument("--out", default="lightcurve.csv",
                   help="output filename; written inside the results folder")
    r.add_argument("--target-name", dest="target_name",
                   help="target name — used as the results folder name")
    r.add_argument("--outdir", help="results folder (default: ./<target-name>)")
    r.add_argument("--lat", type=float, help="site latitude (enables BJD_TDB)")
    r.add_argument("--lon", type=float, help="site longitude, east positive")
    r.add_argument("--elevation", type=float, default=0.0)
    r.add_argument("--fit", action="store_true", help="fit the transit model")
    r.add_argument("--predicted-mid", type=float,
                   help="predicted mid-transit time, for O-C")
    r.add_argument("--epoch-bjd", type=float, dest="epoch_bjd",
                   help="reference transit epoch (BJD_TDB) from the archive; "
                        "with --period, the predicted mid-time for THIS night "
                        "is computed for you")
    r.add_argument("--period", type=float, dest="period_days",
                   help="orbital period in days, used with --epoch-bjd")
    r.add_argument("--predicted-mid-system", dest="pred_system",
                   choices=["bjd_tdb", "jd_utc"], default="bjd_tdb",
                   help="time system of --predicted-mid. AstroImageJ reports "
                        "geocentric JD(UTC); the NASA archive reports BJD_TDB. "
                        "Mixing them biases O-C by the barycentric correction, "
                        "up to 8 minutes.")
    r.add_argument("--duration-hours", type=float)
    r.add_argument("--depth-ppm", type=float)
    r.add_argument("--plot", help="write a PNG light curve to this path")
    r.add_argument("--aavso-obscode", dest="aavso_obscode",
                   help="your AAVSO observer code; supplying it writes an "
                        "AAVSO Exoplanet Database report file")
    r.add_argument("--aavso-filter", dest="aavso_filter",
                   help="AAVSO filter ShortName (e.g. R, V, CV for clear). "
                        "Defaults to --filter if it is a valid designation.")
    r.add_argument("--no-quality-filter", action="store_true",
                   dest="no_quality_filter",
                   help="keep frames that N.I.N.A.'s history marks as badly "
                        "focused or guided")
    r.add_argument("--exposure", type=float,
                   help="exposure time in seconds; read from the FITS headers "
                        "when omitted")
    r.add_argument("--binning", default="1x1",
                   help="camera binning as AAVSO expects it (1x1, 2x2...)")
    r.add_argument("--star-name", dest="star_name",
                   help="host star name for the AAVSO report; defaults to the "
                        "target name with any trailing planet letter removed")
    r.add_argument("--fwhm", type=float,
                   help="override the measured session FWHM, in pixels")
    r.add_argument("--min-transparency", type=float, default=0.6,
                   dest="min_transparency",
                   help="drop frames whose summed comparison flux falls below "
                        "this fraction of the session median (cloud)")
    r.add_argument("--trim-start", type=float, default=0.0, dest="trim_start",
                   help="discard this many minutes from the start of the run")
    r.add_argument("--trim-end", type=float, default=0.0, dest="trim_end",
                   help="discard this many minutes from the end of the run")
    r.add_argument("--exclude-bjd", type=float, nargs=2, action="append",
                   metavar=("START", "END"), dest="exclude_bjd",
                   help="discard frames between two full BJD_TDB values, as "
                        "read off the plot (repeat for more windows)")
    r.add_argument("--model", choices=["trapezoid", "ld", "both"],
                   default="trapezoid",
                   help="transit model: 'trapezoid' (robust, depth reads ~10%% "
                        "low), 'ld' (limb-darkened, correct depth), or 'both' "
                        "to compare them on the same data")
    r.add_argument("--no-detrend-airmass", action="store_false",
                   dest="detrend_airmass",
                   help="skip fitting a differential-extinction term against "
                        "airmass (on by default when --lat/--lon are given)")
    r.add_argument("--fix-duration", action="store_true", dest="fix_duration",
                   help="hold transit duration at --duration-hours; removes a "
                        "degeneracy that destabilizes fits on noisy data")
    r.add_argument("--max-aperture-scale", type=float, default=2.6,
                   dest="max_aperture_scale",
                   help="largest aperture to try, as a multiple of FWHM "
                        "(default 2.6; raise it if the scan reports the best "
                        "aperture is the largest tried)")
    r.add_argument("--aperture-scale", type=float, dest="aperture_scale",
                   help="fix the aperture at this multiple of FWHM instead "
                        "of scanning for the best")
    r.set_defaults(func=cmd_run, detrend_airmass=True)

    y = sub.add_parser("sync", help="copy frames from the capture device, "
                                    "deferred until the session is over")
    y.add_argument("--source", required=True,
                   help=r"capture device folder, e.g. \\ASIAIR\sdcard\Autorun")
    y.add_argument("--dest", required=True, help="local destination folder")
    y.add_argument("--start", help="wait until this local time first (HH:MM)")
    y.add_argument("--after-idle", type=float, dest="after_idle",
                   help="wait until no file has changed for this many minutes; "
                        "detects the end of a plan without needing to know it")
    y.add_argument("--poll", type=float, default=30.0,
                   help="seconds between idle checks (default 30)")
    y.add_argument("--throttle", type=float, default=0.5,
                   help="seconds between file copies (default 0.5)")
    y.add_argument("--settle", type=float, default=5.0,
                   help="seconds a file must be size-stable before copying")
    y.add_argument("--dry-run", action="store_true", dest="dry_run")
    y.set_defaults(func=cmd_sync)

    # "night" takes every argument "run" does, plus the sync and calibration
    # folders, so one command covers copy -> calibrate -> solve -> measure.
    ngt = sub.add_parser(
        "night", parents=[r], conflict_handler="resolve",
        help="the whole chain: wait, copy, calibrate, solve, measure")
    ngt.add_argument("--source", help="capture device folder to copy from; "
                                      "omit if the frames are already local")
    ngt.add_argument("--lights-root", required=True, dest="lights_root",
                     help="local folder holding (or to receive) the lights")
    ngt.add_argument("--bias")
    ngt.add_argument("--darks")
    ngt.add_argument("--flats")
    ngt.add_argument("--start", help="wait until this local time (HH:MM)")
    ngt.add_argument("--after-idle", type=float, dest="after_idle",
                     default=15.0,
                     help="start once the source has been unchanged this many "
                          "minutes (default 15)")
    ngt.add_argument("--poll", type=float, default=30.0)
    ngt.add_argument("--nina-api", dest="nina_api",
                     help="N.I.N.A. Advanced API address, e.g. "
                          "http://192.168.86.246:1888 — wait for the sequence "
                          "to finish instead of watching for an idle folder, "
                          "and record per-frame focus and guiding")
    ngt.add_argument("--fov", type=float, help="field height in degrees, "
                                               "speeds plate solving")
    ngt.add_argument("--no-solve", action="store_true", dest="no_solve",
                     help="skip plate solving; unsolved frames are ignored")
    ngt.add_argument("--recalibrate", action="store_true",
                     help="recalibrate even if calibrated frames exist")
    ngt.set_defaults(func=cmd_night, detrend_airmass=True)

    sv = sub.add_parser("serve",
                        help="run a phone-friendly web page for this computer")
    sv.add_argument("--host", default="0.0.0.0",
                    help="interface to bind (default all, so a phone can reach it)")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--no-token", action="store_true", dest="no_token",
                    help="skip the URL token; only on a trusted network")
    sv.add_argument("--new-token", action="store_true", dest="new_token",
                    help="replace the saved token; earlier addresses stop working")
    sv.set_defaults(func=cmd_serve)

    k = sub.add_parser("check", help="report which frames have a usable WCS")
    k.add_argument("--lights", required=True)
    k.set_defaults(func=cmd_check)

    v = sub.add_parser("solve", help="plate solve frames with ASTAP (writes WCS)")
    v.add_argument("--lights", required=True)
    v.add_argument("--ra", type=float, help="approximate field RA in degrees")
    v.add_argument("--dec", type=float, help="approximate field Dec in degrees")
    v.add_argument("--radius-deg", type=float, default=10.0,
                   dest="radius_deg", help="search radius around --ra/--dec")
    v.add_argument("--fov", type=float, help="field height in degrees, speeds solving")
    v.set_defaults(func=cmd_solve)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
