"""
Comparison-star selection.

This is the step amateurs most often get wrong, and the one AstroImageJ
leaves entirely manual. Bad comparison stars are the difference between a
clean 3 mmag light curve and an unusable one.

Selection criteria, in the order they matter:

1. **Brightness** — fainter than the target costs you (within ~1.5 mag,
   past that it's rejected outright): a fainter comp only adds shot noise.
   Brighter than the target is close to free, up to ~3x that tolerance —
   the risk there is saturation/non-linearity, not "too good."
2. **Color** — similar BP-RP to the target. Differential atmospheric
   extinction is color-dependent, so a red comparison against a blue target
   introduces a slow trend across the night that mimics (or hides) a transit.
3. **Isolation** — no neighbor within the photometric aperture; blends
   corrupt the flux.
4. **Non-variability** — Gaia's variability flag plus a stability check
   against the actual frames.
5. **Proximity** — closer to the target means more similar airmass and
   optical path, but this matters far less than 1-3, so it's the tiebreak.

Ensemble photometry (summing several comparisons) beats a single star:
the combined reference has lower shot noise, and one misbehaving star is
diluted rather than fatal.
"""

from __future__ import annotations

from dataclasses import dataclass

from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table


@dataclass
class CompCandidate:
    ra_deg: float
    dec_deg: float
    mag: float
    color: float | None
    sep_arcmin: float
    score: float
    reasons: list[str]


CACHE_DIR = Path.home() / ".transitphot" / "gaia"
VSX_CACHE_DIR = Path.home() / ".transitphot" / "vsx"


def _cache_path(ra_deg, dec_deg, radius_arcmin, mag_limit) -> Path:
    # n/s for the declination sign, so the filename reads the way a human
    # expects; "p" stands in for the decimal point only.
    sign = "n" if dec_deg >= 0 else "s"
    key = (f"ra{ra_deg:.4f}_dec{sign}{abs(dec_deg):.4f}"
           f"_r{radius_arcmin:.1f}_g{mag_limit:.1f}")
    return CACHE_DIR / (key.replace(".", "p") + ".ecsv")


def _with_timeout(fn, seconds: float):
    """
    Run fn() and give up after `seconds`.

    A retry loop is useless against a call that never returns, and
    astroquery's async TAP job has no timeout of its own: when ESA's archive
    accepted the job and then stopped answering, this blocked for hours in
    the middle of an unattended run.

    The worker is a daemon thread, so an abandoned query cannot keep the
    process alive. Returns (value, None) or (None, error).
    """
    import threading

    box = {}

    def work():
        try:
            box["value"] = fn()
        except BaseException as exc:                     # noqa: BLE001
            box["error"] = exc
        finally:
            # Thread ids are reused once a thread ends; don't let a later,
            # unrelated thread inherit this one's mute.
            _MUTED.discard(threading.get_ident())

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        # The abandoned query keeps running and astroquery prints whatever
        # the server finally says ("500 Error 500: null" on a Gaia outage)
        # straight into the middle of the run's log, minutes later, where it
        # reads as a failure of whatever step is running then — the fit, on
        # a TOI-3629 b run. Silence that thread only.
        _mute_thread(t)
        return None, TimeoutError(f"no answer after {seconds:.0f}s")
    return box.get("value"), box.get("error")


_MUTED: set = set()


class _ThreadFilter:
    """A stream that drops writes from muted threads and passes the rest."""

    def __init__(self, stream):
        self._stream = stream

    def write(self, text):
        import threading
        if threading.get_ident() in _MUTED:
            return len(text)
        return self._stream.write(text)

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _mute_thread(t) -> None:
    import sys
    _MUTED.add(t.ident)
    for name in ("stdout", "stderr"):
        s = getattr(sys, name)
        if s is not None and not isinstance(s, _ThreadFilter):
            setattr(sys, name, _ThreadFilter(s))



# CDS's own mirrors, in the order worth trying. Several historical
# mirror hostnames (Cambridge, IUCAA) turned out to be dead - one
# actively refuses the connection, the other's DNS doesn't resolve at
# all anymore - not just slow, genuinely decommissioned, so they're not
# worth a timeout's wait. Checked live rather than trusting old
# references: on the day this was written, only the primary and Harvard
# actually answered. This list is a reasonable bet, not a guarantee -
# mirror uptime changes - but trying the dead ones costs a full timeout
# each for nothing.
_VIZIER_MIRRORS = ("vizier.cds.unistra.fr", "vizier.cfa.harvard.edu")


def _query_vizier_gaia(ra_deg, dec_deg, radius_arcmin, mag_limit,
                       server: str | None = None):
    """
    The same Gaia DR3 catalog, served by CDS instead of ESA.

    Different organization, different infrastructure: when ESA's archive is
    down — as it was, with a 500, in the middle of an unattended night — CDS
    is usually still answering. VizieR names the columns differently, so map
    them onto what the rest of this module expects.

    `server` selects a specific VizieR mirror (see _VIZIER_MIRRORS) rather
    than CDS's own primary host, for when CDS itself is the one having
    trouble, not just ESA.

    Returns None rather than raising, so the caller can fall through.
    """
    try:
        from astroquery.vizier import Vizier
        kw = dict(columns=["Source", "RA_ICRS", "DE_ICRS", "Gmag", "BP-RP",
                           "RUWE", "VarFlag"],
                  column_filters={"Gmag": f"<{mag_limit}"},
                  row_limit=-1, timeout=120)
        if server:
            kw["vizier_server"] = server
        v = Vizier(**kw)
        res = v.query_region(SkyCoord(ra_deg * u.deg, dec_deg * u.deg),
                             radius=radius_arcmin * u.arcmin,
                             catalog="I/355/gaiadr3")
    except Exception:                                    # noqa: BLE001
        return None
    if not res or len(res[0]) == 0:
        return None

    t = res[0]
    out = Table()
    try:
        out["source_id"] = t["Source"]
        out["ra"] = np.asarray(t["RA_ICRS"], dtype=float)
        out["dec"] = np.asarray(t["DE_ICRS"], dtype=float)
        out["phot_g_mean_mag"] = np.asarray(t["Gmag"], dtype=float)
        out["bp_rp"] = (np.asarray(t["BP-RP"], dtype=float)
                        if "BP-RP" in t.colnames
                        else np.full(len(t), np.nan))
        out["ruwe"] = (np.asarray(t["RUWE"], dtype=float)
                       if "RUWE" in t.colnames else np.zeros(len(t)))
        # VizieR reports variability as a flag column when it reports it at
        # all; anything we cannot read becomes NOT_AVAILABLE, which is how
        # Gaia itself marks "not assessed".
        if "VarFlag" in t.colnames:
            out["phot_variable_flag"] = [str(x) for x in t["VarFlag"]]
        else:
            out["phot_variable_flag"] = ["NOT_AVAILABLE"] * len(t)
    except Exception:                                    # noqa: BLE001
        return None
    return out


def _query_aip_gaia(ra_deg, dec_deg, radius_arcmin, mag_limit):
    """
    The same Gaia DR3 catalog and schema, served by AIP (Potsdam, Germany)
    - a DPAC partner data center with its own independent copy of the
    archive, not a proxy in front of ESA's. Confirmed live: the exact
    query this module sends to ESA's own archive (same table name,
    same columns) returns correct results here too, even while ESA's
    own archive and CDS/VizieR were both struggling at once.

    Queried with a plain HTTP request rather than astroquery's TapPlus
    client: that client fails against this specific server with a 406
    ("Could not satisfy the request Accept header") on both its sync
    and async submission paths - a content-negotiation quirk of AIP's
    TAP implementation the client doesn't handle, not a problem with
    the data or the query itself. Parsed as VOTable regardless of the
    FORMAT requested: this server returns VOTable XML either way (a
    requested FORMAT=csv was silently ignored and came back as XML,
    confirmed live), so ask astropy's own VOTable parser to read it
    rather than fight the server's format negotiation. Its "source_id"
    column also comes back renamed to "datalinkID" - a DataLink
    convention on AIP's side, not a different quantity (confirmed by
    the values being Gaia source IDs).

    Returns None rather than raising, so the caller can fall through.
    """
    import io
    import urllib.parse
    import urllib.request

    # TOP matters here beyond trimming the result: AIP's sync endpoint has
    # its own server-side statement timeout, and an unbounded SELECT over
    # this WHERE clause hit it (confirmed live: "canceling statement due
    # to statement timeout") even for an ordinary field that returned
    # only a few dozen rows once allowed to - a query-planning
    # difference, not a genuinely large result. 3000 is comfortably
    # above what a real comparison-star search radius returns in
    # practice.
    q = (f"SELECT TOP 3000 source_id, ra, dec, phot_g_mean_mag, bp_rp, "
        f"ruwe, phot_variable_flag FROM gaiadr3.gaia_source WHERE "
        f"1=CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra_deg}, {dec_deg}, {radius_arcmin / 60.0})) "
        f"AND phot_g_mean_mag < {mag_limit}")
    url = "https://gaia.aip.de/tap/sync?" + urllib.parse.urlencode({
        "REQUEST": "doQuery", "LANG": "ADQL", "QUERY": q})
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "transitphot"})
        with urllib.request.urlopen(req, timeout=120) as r:
            payload = r.read()
    except Exception:                                    # noqa: BLE001
        return None

    try:
        from astropy.io.votable import parse_single_table
        t = parse_single_table(io.BytesIO(payload)).to_table()
        if len(t) == 0:
            return None
        id_col = "source_id" if "source_id" in t.colnames else "datalinkID"
        out = Table()
        out["source_id"] = np.asarray(t[id_col], dtype=np.int64)
        out["ra"] = np.asarray(t["ra"], dtype=float)
        out["dec"] = np.asarray(t["dec"], dtype=float)
        out["phot_g_mean_mag"] = np.asarray(t["phot_g_mean_mag"], dtype=float)
        out["bp_rp"] = np.asarray(t["bp_rp"], dtype=float)
        out["ruwe"] = np.asarray(t["ruwe"], dtype=float)
        out["phot_variable_flag"] = [str(x) for x in t["phot_variable_flag"]]
    except Exception:                                    # noqa: BLE001
        return None
    return out


def query_field(ra_deg: float, dec_deg: float, radius_arcmin: float = 20.0,
                mag_limit: float = 16.0, attempts: int = 2,
                use_cache: bool = True, timeout_s: float = 90.0) -> Table:
    """
    Fetch Gaia sources in the field.

    Cached on disk and retried, because this is the one step that depends on
    somebody else's server staying up. The Gaia archive is explicitly warning
    of instability ahead of DR4, and a 500 here otherwise throws away a whole
    night's unattended processing at the final step — the frames are fine,
    but the run dies and needs a human.

    The field for a given target does not change, so a cached answer is as
    good as a fresh one and removes the dependency entirely on a re-run.
    """
    import time as _time

    cache = _cache_path(ra_deg, dec_deg, radius_arcmin, mag_limit)
    if use_cache and cache.exists():
        try:
            t = Table.read(cache, format="ascii.ecsv")
            print(f"Comparison catalog from cache ({len(t)} sources; "
                  f"delete {cache} to refresh)")
            return t
        except Exception:                                # noqa: BLE001
            pass

    from astroquery.gaia import Gaia

    q = f"""
    SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp,
           phot_variable_flag, ruwe
    FROM gaiadr3.gaia_source
    WHERE CONTAINS(POINT('ICRS', ra, dec),
                   CIRCLE('ICRS', {ra_deg}, {dec_deg}, {radius_arcmin / 60.0})) = 1
      AND phot_g_mean_mag < {mag_limit}
    """

    last = None
    for i in range(attempts):
        table, last = _with_timeout(
            lambda: Gaia.launch_job_async(q).get_results(), timeout_s)
        if table is not None and last is None:
            break
        if i < attempts - 1:
            wait = 15 * (i + 1)
            print(f"  Gaia query failed ({last}); retrying in {wait}s "
                  f"({attempts - i - 1} left)")
            _time.sleep(wait)
        table = None
    else:
        print(f"  Gaia archive unavailable ({last}); trying VizieR for the "
              f"same catalog")
        table = None
        verr = None
        for mi, mirror in enumerate(_VIZIER_MIRRORS):
            label = "primary" if mi == 0 else f"mirror {mirror}"
            # _query_vizier_gaia's own Vizier client is allowed up to 120s
            # internally - timing the outer wait at the Gaia attempt's
            # timeout_s (90s by default) raced it: a VizieR query
            # answering anywhere between 90-120s, exactly within its own
            # allowance, got reported as a failure here moments before it
            # actually succeeded (seen in the wild - "Query finished"
            # logged right after this path had already given up). Give
            # the outer wait real margin over the inner client's own
            # timeout instead of reusing an unrelated one.
            table, verr = _with_timeout(
                lambda m=mirror: _query_vizier_gaia(
                    ra_deg, dec_deg, radius_arcmin, mag_limit, server=m),
                max(timeout_s, 130.0))
            if table is not None and verr is None:
                if mi > 0:
                    print(f"  VizieR {label} answered")
                break
            if mi < len(_VIZIER_MIRRORS) - 1:
                print(f"  VizieR {label} failed ({verr}); trying the next "
                      f"mirror")
            table = None
        if table is not None:
            print(f"  VizieR returned {len(table)} sources")
        else:
            print(f"  VizieR unavailable too ({verr}); trying AIP's "
                  f"independent copy of the archive")
            table, aerr = _with_timeout(
                lambda: _query_aip_gaia(ra_deg, dec_deg, radius_arcmin,
                                        mag_limit), 130.0)
            if table is None:
                raise SystemExit(
                    f"Neither the Gaia archive, VizieR, nor AIP answered "
                    f"({last} / {verr} / {aerr}).\n"
                    f"The frames are fine — re-run this step when one of "
                    f"them is back.")
            print(f"  AIP returned {len(table)} sources")

    if use_cache:
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            table.write(cache, format="ascii.ecsv", overwrite=True)
        except Exception:                                # noqa: BLE001
            pass
    return table


def _vsx_cache_path(ra_deg, dec_deg, radius_arcmin) -> Path:
    sign = "n" if dec_deg >= 0 else "s"
    key = f"ra{ra_deg:.4f}_dec{sign}{abs(dec_deg):.4f}_r{radius_arcmin:.1f}"
    return VSX_CACHE_DIR / (key.replace(".", "p") + ".ecsv")


def _vsx_cache_age(path: Path) -> str:
    import time as _time
    days = (_time.time() - path.stat().st_mtime) / 86400.0
    return f"{days * 24:.1f}h old" if days < 1 else f"{days:.1f}d old"


def _vsx_from_cache(cache: Path):
    """
    Fall back to a previous successful VSX answer for this exact field.

    Caught on WASP-93 b: VizieR was down, the run fell back to Gaia's flag
    alone, and a known eclipsing binary VSX had already flagged in an
    earlier, successful query of this same field (T-Cas0-02641, not
    Gaia-variable-flagged) slipped into the comparison pool and took an
    11% weight in the final ensemble. A query that answered once for this
    field doesn't go stale fast enough to prefer "no screening at all"
    over "slightly old screening."
    """
    if not cache.exists():
        return None
    try:
        t = Table.read(cache, format="ascii.ecsv")
    except Exception:                                    # noqa: BLE001
        return None
    coords = SkyCoord(np.asarray(t["ra"], dtype=float) * u.deg,
                      np.asarray(t["dec"], dtype=float) * u.deg)
    names = [str(x) for x in t["name"]]
    types = [str(x) for x in t["type"]]
    print(f"  VSX unreachable; using {len(names)} known variable(s) from a "
          f"previous query of this field ({_vsx_cache_age(cache)}, "
          f"delete {cache} to drop it) instead of screening on Gaia's flag "
          f"alone")
    return coords, names, types


def _write_vsx_cache(cache: Path, coords, names, types) -> None:
    try:
        VSX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        Table({"ra": coords.ra.deg, "dec": coords.dec.deg,
              "name": names, "type": types}).write(
            cache, format="ascii.ecsv", overwrite=True)
    except Exception:                                    # noqa: BLE001
        pass


def query_vsx(ra_deg: float, dec_deg: float, radius_arcmin: float = 20.0):
    """
    Known variable stars in the field, from AAVSO's VSX via VizieR.

    Gaia's phot_variable_flag is sparse: it reads VARIABLE only for sources
    Gaia's own variability pipeline classified, and NOT_AVAILABLE — "not
    assessed", not "constant" — for almost everything else. VSX aggregates
    ASAS-SN, ZTF, Kepler, TESS and decades of other surveys, so it catches
    far more of the variables that would otherwise pass as comparisons.

    Cached on disk like query_field's Gaia results, for the same reason:
    the field's known variables don't change night to night, and a VizieR
    outage otherwise silently weakens variable screening instead of
    failing loudly — the worse failure mode, since nothing about "VSX
    unreachable" looks dangerous until a known eclipsing binary has
    already been measured as a comparison star.

    Returns (SkyCoord, names, types): from a live query, from a cached one
    if VizieR can't be reached, or None if neither is available — in which
    case the caller carries on with Gaia's flag alone.
    """
    cache = _vsx_cache_path(ra_deg, dec_deg, radius_arcmin)
    try:
        from astroquery.vizier import Vizier
        v = Vizier(columns=["Name", "Type", "RAJ2000", "DEJ2000"],
                   row_limit=-1, timeout=60)
        res = v.query_region(SkyCoord(ra_deg * u.deg, dec_deg * u.deg),
                             radius=radius_arcmin * u.arcmin,
                             catalog="B/vsx/vsx")
    except Exception:                                    # noqa: BLE001
        return _vsx_from_cache(cache)
    if not res or len(res[0]) == 0:
        coords, names, types = SkyCoord([], [], unit="deg"), [], []
        _write_vsx_cache(cache, coords, names, types)
        return coords, names, types
    t = res[0]
    try:
        coords = SkyCoord(t["RAJ2000"], t["DEJ2000"], unit=(u.deg, u.deg))
    except Exception:                                    # noqa: BLE001
        coords = SkyCoord(t["RAJ2000"], t["DEJ2000"],
                          unit=(u.hourangle, u.deg))
    names = [str(x) for x in t["Name"]]
    types = [str(x) for x in t["Type"]] if "Type" in t.colnames else [""] * len(t)
    _write_vsx_cache(cache, coords, names, types)
    return coords, names, types


def target_color_from(sources: Table, ra_deg: float, dec_deg: float,
                      max_sep_arcsec: float = 3.0) -> float | None:
    """
    The target's own BP-RP color, taken from the same Gaia query.

    Color matching needs the target's color to compare against. Without it
    the check silently does nothing, which is exactly what happened: the
    selection accepted a target_color but was never given one.
    """
    if len(sources) == 0:
        return None
    tgt = SkyCoord(ra_deg * u.deg, dec_deg * u.deg)
    coords = SkyCoord(sources["ra"], sources["dec"], unit="deg")
    sep = tgt.separation(coords).arcsec
    i = int(np.argmin(sep))
    if sep[i] > max_sep_arcsec:
        return None
    c = sources["bp_rp"][i]
    if c is np.ma.masked or c is None:
        return None
    try:
        return float(c)
    except (TypeError, ValueError):
        return None


def color_tolerance_for(filter_band: str | None) -> float:
    """
    How closely a comparison star's color must match the target.

    Differential atmospheric extinction is wavelength-dependent, so a color
    mismatch produces a slow trend across the night as airmass changes. A
    narrower, redder passband reduces (but does not remove) the effect:
    two stars of different spectral type still have different effective
    wavelengths within the same filter.
    """
    if not filter_band:
        return 0.5
    b = filter_band.strip().upper().rstrip("C")
    if b in {"L", "LUM", "CLEAR", "C", "NONE"}:
        return 0.4          # widest band, strongest color dependence
    if b in {"B", "G", "V"}:
        return 0.5
    if b in {"R"}:
        return 0.8          # narrower and redder: more forgiving
    if b in {"I", "IR", "SLOAN I", "IZ"}:
        return 1.0
    return 0.5


def select(target_ra: float, target_dec: float, target_mag: float,
           sources: Table, n: int = 5,
           mag_tolerance: float = 1.5,
           bright_mag_tolerance: float | None = None,
           color_tolerance: float | None = None,
           min_separation_arcsec: float = 15.0,
           target_color: float | None = None,
           filter_band: str | None = None,
           variables=None,
           rejected: list | None = None,
           vsx_match_arcsec: float = 5.0) -> list[CompCandidate]:
    """
    Rank field stars as comparison candidates. Returns the best `n`.

    The score is deliberately interpretable — each candidate carries the
    reasons it ranked where it did, so a user can sanity-check the choice
    instead of trusting a black box.

    Brightness is scored asymmetrically. A comparison *fainter* than the
    target only adds shot noise with nothing to offset it, so that side
    keeps the tight `mag_tolerance` and a real penalty. A comparison
    *brighter* than the target lowers the ensemble's noise floor — the
    classic "match within ~1 mag" convention exists to equalize saturation
    risk and sky-background fraction, not because brighter is bad — so it
    gets a much wider allowance (`bright_mag_tolerance`, default 3x) and a
    light penalty. Without this split, a faint target with plenty of
    brighter field stars available still gets matched to comps as noisy as
    itself, because "closest match" outscores "much lower noise."
    """
    if bright_mag_tolerance is None:
        bright_mag_tolerance = mag_tolerance * 3.0
    if color_tolerance is None:
        color_tolerance = color_tolerance_for(filter_band)

    # match_to_catalog_sky's self-match below needs at least two points to
    # find anything other than itself; with 0 or 1, it raises a generic
    # ValueError ("catalog cannot be a scalar or length-0") instead of
    # explaining what actually happened. An empty `sources` means every
    # catalog star this field query found landed outside the frame on its
    # own WCS, which is a pointing/WCS problem worth its own diagnosis, not
    # a crash deep inside isolation-testing math — the caller already
    # raises a clear "no suitable comparison stars" error for an empty
    # return, so return cleanly and let it.
    if len(sources) < 2:
        return []

    tgt = SkyCoord(target_ra * u.deg, target_dec * u.deg)
    coords = SkyCoord(sources["ra"], sources["dec"], unit="deg")
    seps = tgt.separation(coords).arcmin

    # Known variables from VSX: index each Gaia source to its nearest entry.
    vsx_hit = [None] * len(sources)
    if variables is not None and len(variables[0]) > 0:
        vcoords, vnames, vtypes = variables
        vi, vsep, _ = coords.match_to_catalog_sky(vcoords)
        for i in range(len(sources)):
            if vsep[i].arcsec <= vsx_match_arcsec:
                vsx_hit[i] = (vnames[vi[i]], vtypes[vi[i]])

    # Pairwise separations, for isolation testing
    idx, sep2d, _ = coords.match_to_catalog_sky(coords, nthneighbor=2)
    nearest_arcsec = sep2d.arcsec

    out: list[CompCandidate] = []
    for i, row in enumerate(sources):
        mag = float(row["phot_g_mean_mag"])
        color = float(row["bp_rp"]) if row["bp_rp"] is not np.ma.masked else None
        sep = float(seps[i])

        if sep < 0.05:                       # this is the target itself
            continue
        fainter = mag - target_mag           # positive: comp is fainter
        if fainter > 0:
            if fainter > mag_tolerance:
                continue
        else:
            if -fainter > bright_mag_tolerance:
                continue
        if nearest_arcsec[i] < min_separation_arcsec:
            continue                          # blended with a neighbor
        if str(row["phot_variable_flag"]).upper().startswith("VARIABLE"):
            if rejected is not None:
                rejected.append((mag, sep, "flagged variable by Gaia"))
            continue
        if vsx_hit[i] is not None:
            if rejected is not None:
                name, vtype = vsx_hit[i]
                rejected.append((mag, sep, f"known variable {name}"
                                 + (f" ({vtype})" if vtype else "")
                                 + " in VSX"))
            continue

        reasons = []
        score = 100.0

        if fainter > 0:
            score -= (fainter / mag_tolerance) * 30
            reasons.append(f"Δmag {fainter:+.2f} (fainter)")
        else:
            score -= (-fainter / bright_mag_tolerance) * 5
            reasons.append(f"Δmag {fainter:+.2f} (brighter — lower noise)")

        if target_color is not None and color is not None:
            dcol = abs(color - target_color)
            score -= min(dcol / color_tolerance, 2.0) * 25
            reasons.append(f"ΔBP-RP {dcol:.2f}")
            if dcol > color_tolerance:
                reasons.append("color mismatch — extinction trend risk")

        score -= min(sep / 20.0, 1.0) * 10
        reasons.append(f"{sep:.1f}' away")

        if float(row["ruwe"] or 0) > 1.4:
            score -= 15
            reasons.append("high RUWE — possible unresolved binary")

        out.append(CompCandidate(float(row["ra"]), float(row["dec"]), mag,
                                 color, sep, round(score, 1), reasons))

    out.sort(key=lambda c: -c.score)
    return out[:n]


def check_stability(fluxes: np.ndarray, threshold: float = 0.02) -> np.ndarray:
    """
    Post-hoc check against the actual data, measured DIFFERENTIALLY.

    Critical subtlety: clouds, transparency changes and airmass dim every
    star in the field together. Differential photometry divides that out, so
    common-mode variation is exactly what we must NOT penalize. An earlier
    version of this function tested each star's raw flux scatter and rejected
    every comparison on a partly cloudy night — discarding good data for the
    one reason that doesn't matter.

    So: normalize each star against the ensemble of the *others*, then test
    the residual scatter. That isolates variation intrinsic to the star (real
    variability, drift onto a bad column, a satellite trail) from variation
    shared by the whole field.

    fluxes: (n_stars, n_frames)
    Returns a boolean mask of stars to keep.
    """
    fluxes = np.asarray(fluxes, dtype=float)
    n_stars = fluxes.shape[0]
    if n_stars == 1:
        return np.array([True])

    scatters = _differential_scatter(fluxes)
    finite = np.isfinite(scatters)
    keep = finite & (scatters < threshold)
    if keep.sum() == 0 and finite.any():
        # Everything looked marginal (a genuinely rough night). Keep the best
        # half rather than failing outright — a noisy curve beats no curve,
        # and the reported scatter tells the user what they got.
        order = np.argsort(np.where(finite, scatters, np.inf))
        keep[order[:max(n_stars // 2, 1)]] = True
    return keep


def _differential_scatter(fluxes: np.ndarray) -> np.ndarray:
    """
    Each star's robust (MAD) scatter against the MEDIAN of the others'
    median-normalized fluxes, as a fraction.

    The reference used to be the plain sum of the others. A sum is dominated
    by its brightest member, so one bright star drifting — on TOI-6303 b, a
    15% walk across the meridian flip — moved every other star's reference by
    nearly as much and charged that drift to all of them: genuinely steady
    candidates at ~5,000 ppm were reported at 85,000-90,000, and those numbers
    then set the ensemble weights. A median of normalized fluxes is common-
    mode (transparency still divides out) but cannot be dragged by one star.
    """
    fluxes = np.asarray(fluxes, dtype=float)
    n = fluxes.shape[0]
    out = np.full(n, np.nan)
    if n < 2:
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        meds = np.nanmedian(fluxes, axis=1, keepdims=True)
        norm = np.where(meds > 0, fluxes / meds, np.nan)
        for i in range(n):
            ref = np.nanmedian(np.delete(norm, i, axis=0), axis=0)
            ratio = norm[i] / ref
            m = np.nanmedian(ratio)
            if np.isfinite(m) and m != 0:
                # robust scatter: MAD isn't thrown off by a few bad frames
                out[i] = 1.4826 * np.nanmedian(np.abs(ratio / m - 1.0))
    return out


def stability_report(fluxes: np.ndarray) -> np.ndarray:
    """Differential scatter per star, in ppm — for reporting to the user."""
    return _differential_scatter(fluxes) * 1e6


def color_extinction_coefficient(comp_flux: np.ndarray, colors: np.ndarray,
                                 airmass: np.ndarray,
                                 min_spread: float = 0.15,
                                 min_air_span: float = 0.2,
                                 max_abs_k: float = 0.1,
                                 say=None) -> float | None:
    """
    Measure tonight's color-dependent (second-order) extinction from the
    comparison stars' own mutual trends, independent of the target.

    First-order (gray) extinction dims every star by the same fraction per
    airmass and divides out of a differential ratio automatically. Color
    extinction does not: a blue star and a red star dim at different rates,
    so on a night with a wide airmass range, any two comparisons with
    different Gaia BP-RP will show a real, airmass-correlated drift in
    their mutual flux ratio. That drift has nothing to do with a transit
    and everything to do with the atmosphere, which makes it the right
    (and only) place to measure the coefficient — fitting it from the
    target's own curve at the same time would be measuring the same
    effect twice with one piece of data, degenerate with the existing
    gray-extinction term in fitting.trapezoid().

    For each comparison, its ratio to the (unweighted) sum of all the
    OTHERS is normalized by its own median — removing each star's zero
    point — leaving a residual that should be flat at zero. Regressing
    that residual against (this star's color minus the others' mean
    color) x (airmass - median airmass), pooled over every comparison and
    every frame, gives a single coefficient: how many magnitudes of extra
    extinction per airmass a star picks up per unit of BP-RP.

    Returns mag/airmass per BP-RP unit, or None when the comparisons don't
    span enough color (min_spread, in BP-RP) to measure it reliably — a
    tight color match is good for differential photometry but leaves
    nothing here to regress against.

    It also returns None when the night's airmass range is under
    min_air_span, or the fitted value is beyond max_abs_k. Real
    second-order coefficients are a few hundredths of a magnitude per
    airmass per unit color. On TOI-4012.01 (airmass 1.09-1.14) the
    regression had nothing to lever against and returned -0.456, which
    was then applied as an invented 889 ppm swing through the transit.
    """
    comp_flux = np.asarray(comp_flux, dtype=float)
    colors = np.asarray(colors, dtype=float)
    airmass = np.asarray(airmass, dtype=float)
    n_stars = comp_flux.shape[0]
    has_color = np.isfinite(colors)
    if n_stars < 3 or has_color.sum() < 3:
        return None
    if np.nanmax(colors[has_color]) - np.nanmin(colors[has_color]) < min_spread:
        return None
    air_span = float(np.nanmax(airmass) - np.nanmin(airmass))
    if not np.isfinite(air_span) or air_span < min_air_span:
        if say:
            say(f"Color-dependent extinction not applied: airmass spans only "
                f"{air_span:.2f} tonight (needs {min_air_span:.2f} to measure)")
        return None

    air_ref = float(np.nanmedian(airmass))
    dair = airmass - air_ref
    xs, ys = [], []
    for i in range(n_stars):
        if not has_color[i]:
            continue
        others = np.delete(comp_flux, i, axis=0)
        other_colors = np.delete(colors, i)
        ok_others = np.isfinite(other_colors)
        if ok_others.sum() < 2:
            continue
        ensemble = np.nansum(others, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = comp_flux[i] / ensemble
        med = np.nanmedian(ratio)
        if not np.isfinite(med) or med <= 0:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.log(ratio / med)
        # Weighted by each other star's own flux level, not a plain average:
        # the ensemble sum's color-extinction response is dominated by
        # whichever stars actually contribute the most photons to it.
        other_levels = np.nanmedian(others[ok_others], axis=1)
        mean_other_color = float(np.sum(other_colors[ok_others] * other_levels)
                                 / np.sum(other_levels))
        dcolor = colors[i] - mean_other_color
        x = dcolor * dair
        ok = np.isfinite(x) & np.isfinite(y)
        xs.append(x[ok])
        ys.append(y[ok])

    if not xs:
        return None
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    # Regression through the origin: each star's own zero point was already
    # removed by normalizing to its median, so the fit has no intercept.
    denom = float(np.sum(x * x))
    if denom <= 0 or x.size < 10:
        return None
    k = float(np.sum(x * y) / denom)
    if abs(k) > max_abs_k:
        if say:
            say(f"Color-dependent extinction not applied: fitted k''={k:+.3f} "
                f"mag/airmass per BP-RP unit is not physical "
                f"(|k''| > {max_abs_k}); the comparisons' trends are noise "
                f"or systematics, not color extinction")
        return None
    return k


def choose_ensemble(target_flux, comp_flux, out_of_transit,
                    max_n: int = 8, min_n: int = 5,
                    say=print) -> list:
    """
    Pick the SET of comparison stars that yields the cleanest light curve.

    Choosing the stars that look steadiest individually is not the same as
    choosing the combination that measures best. Comparison stars share
    errors — colour-dependent extinction, flat-field structure, a gradient
    across the frame — so a star that is mediocre alone can cancel another's
    systematics, and two excellent stars can share the same one.

    So judge each candidate set by what we actually care about: the scatter
    of the target's differential light curve outside transit. Greedy forward
    selection, adding whichever star most improves that, stopping when none
    does. With fifty candidates this costs a few hundred evaluations where
    trying every subset would need millions.

    Each set is scored with a PLAIN SUM of raw fluxes and the robust (MAD)
    scatter, even though the final curve uses median-normalized 1/scatter^2
    weights. That mismatch is deliberate. Scoring with the final weights
    lets every subset tune its own weights to the ~60 out-of-transit points,
    and the search then fits their noise: on TOI-3629 b it looked 15% better
    to the search and came out 7-10% worse on every independent measure.
    In November 2026, eight alternatives (plain sum / normalized / inverse-
    variance reference x MAD / point-to-point / detrended RMS) were tested
    on 13 nights, choosing on alternate blocks of out-of-transit frames and
    judging on the rest; none was reliably better than this one.

    Returns the chosen indices into comp_flux.
    """
    target_flux = np.asarray(target_flux, dtype=float)
    comp_flux = np.asarray(comp_flux, dtype=float)
    oot = np.asarray(out_of_transit, dtype=bool)
    n_comp = comp_flux.shape[0]
    min_n = min(min_n, n_comp)
    max_n = max(max_n, min_n)
    if n_comp <= min_n or oot.sum() < 10:
        return list(range(n_comp))

    def score(idx):
        if not idx:
            return np.inf
        ens = np.nansum(comp_flux[list(idx), :], axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = target_flux / ens
        r = rel[oot]
        r = r[np.isfinite(r)]
        if r.size < 10:
            return np.inf
        m = np.median(r)
        if not np.isfinite(m) or m <= 0:
            return np.inf
        return 1.4826 * np.median(np.abs(r - m)) / m * 1e6

    chosen: list = []
    best = np.inf
    while len(chosen) < min(max_n, n_comp):
        gains = [(score(chosen + [j]), j)
                 for j in range(n_comp) if j not in chosen]
        gains.sort()
        if not gains or not np.isfinite(gains[0][0]):
            break
        s, j = gains[0]

        # Below the floor, keep adding regardless. The scatter of ~60
        # out-of-transit points is itself uncertain by roughly 1/sqrt(2N),
        # about 9%, so a search over many subsets WILL find combinations that
        # fit that noise. A small ensemble also concentrates the weight: a
        # three-star set where one star carries two thirds of it has nothing
        # to balance that star if it misbehaves.
        if len(chosen) < min_n:
            chosen.append(j)
            best = s
            continue

        # Above the floor, only take an extra star if it genuinely helps.
        if s < best * (1.0 - 0.02):
            chosen.append(j)
            best = s
        else:
            break

    say(f"Ensemble search: {len(chosen)} of {n_comp} candidates give the "
        f"cleanest curve ({best:.0f} ppm out of transit)")
    return sorted(chosen)
