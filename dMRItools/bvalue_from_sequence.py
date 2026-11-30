"""
General b-value / b-tensor calculation from arbitrary pulse-sequence gradient arrays.

Implements Eq. (2) of Rashid et al., MRM 2025 (10.1002/mrm.30579):

    B = int_0^TE q(t) (x) q(t) dt,   q(t) = gamma * int_0^t g_eff(t') dt'

where t = 0 is the moment of spin excitation, g_eff is the gradient waveform with the sign
inverted after the 180 refocusing pulse, and the integral runs over *all* gradients (diffusion,
slice excitation + rewinder, crushers, 180 slice selection, readout up to TE).

The input arrays may come from any vendor, have any dwell time and may contain extra data
(pre-excitation gradients, readout after TE, ...). Only three time points are needed and they
are auto-detected unless supplied by the user:

* t_exc  : spin excitation. The point where the slice gradient integrated up to the end of the
           excitation block (excitation + rewinder) is zero.
* t180   : refocusing pulse. Given by the 1 -> -1 transition of an RF marker array, or else the
           point where the cumulative slice-q equals half of its final value (q_slice = 0 at
           the echo requires q_slice(t180) = q_slice(end) / 2).
* TE     : echo. The point of minimum |q| (all axes) around t180 + (t180 - t_exc).

Units: gradients in T/m internally (CSV import converts from mT/m), time in seconds,
b-values in s/m^2 internally (``bunit='s/mm2'`` is the default for the public export helpers).
"""
from dataclasses import dataclass, field
import warnings

import numpy as np
import pandas as pd

GAMMA = 2.6751e8  # rad s^-1 T^-1, same value as waveforms.py

_GRAD_UNITS = {"T/m": 1.0, "mT/m": 1e-3, "uT/m": 1e-6}
_TIME_UNITS = {"s": 1.0, "ms": 1e-3, "us": 1e-6}
_B_UNITS = {"s/m2": 1.0, "s/mm2": 1e-6}


# ----------------------------------------------------------------------------------------------
# Data containers and loading
# ----------------------------------------------------------------------------------------------
@dataclass
class SequenceSet:
    """A set of gradient waveforms sharing one time axis.

    Attributes:
        dt: dwell time in seconds (uniform).
        names: label of every waveform.
        gwf: array (n_waveforms, n_samples, 3) in T/m, axes ordered as x, y, z.
        rf: optional array (n_samples,) marker, 1 before and -1 after the 180 pulse.
    """
    dt: float
    names: list
    gwf: np.ndarray
    rf: np.ndarray = None

    @property
    def t(self):
        return np.arange(self.gwf.shape[1]) * self.dt

    def __len__(self):
        return len(self.names)

    def __getitem__(self, key):
        if isinstance(key, str):
            key = self.names.index(key)
        return self.gwf[key]


def find_axis_columns(columns):
    """Group CSV columns into waveforms by a common prefix and an axis suffix.

    E.g. ``b500_dir1_X, b500_dir1_Y, b500_dir1_Z`` -> ``{'b500_dir1': (colX, colY, colZ)}``.
    Only prefixes for which all three suffixes exist are returned, in the order of appearance.
    """
    groups = {}
    for c in columns:
        for k, s in enumerate(("X", "Y", "Z")):
            tail = "_" + s
            if str(c).endswith(tail):
                groups.setdefault(str(c)[: -len(tail)], [None] * 3)[k] = c
    return {p: tuple(v) for p, v in groups.items() if all(x is not None for x in v)}


def _uniform_time_axis(t, values, rtol=1e-3):
    """Return (dt, values) on a uniform grid; resamples by linear interpolation if needed."""
    d = np.diff(t)
    dt = float(np.median(d))
    if np.all(np.abs(d - dt) <= rtol * dt):
        return dt, values
    t_new = np.arange(t[0], t[-1] + 0.5 * dt, dt)
    return dt, np.stack([np.interp(t_new, t, v) for v in values.T], axis=1)


def load_sequence_csv(path, columns=None, time_col=None, time_unit="us", grad_unit="mT/m",
                      *, dt=None, rf_col=None, select=None, t_start=None,
                      t_stop=None):
    """Load gradient waveforms from a CSV file.

    Args:
        path: CSV file.
        columns: which waveforms to load. Either
            * None: auto-group by axis suffix (e.g. ``name_X, name_Y, name_Z``),
            * dict ``{label: (col_x, col_y, col_z)}``,
            * list of ``(col_x, col_y, col_z)`` tuples (the label is the x column name).
            Selected columns must end in ``_X``, ``_Y``, ``_Z``, respectively.
        time_col: name or index of the time column. None: first column.
            False: no time column; supply ``dt``.
        time_unit: unit of the time column ('s', 'ms', 'us').
        grad_unit: 'T/m', 'mT/m' or 'uT/m'.
        dt: optional dwell time in seconds. If a time column is present, its spacing
            must match dt within 0.1%; otherwise dt is inferred from that column.
        rf_col: optional column holding the 1 / -1 refocusing marker.
        select: optional list of labels (or a callable label -> bool) to keep after grouping.
        t_start, t_stop: optional crop in seconds. NOTE: crop must keep the excitation; times
            used later are relative to the cropped array.
    """
    df = pd.read_csv(path)
    if dt is not None:
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a finite positive dwell time in seconds.")
    if time_col is False:
        if dt is None:
            raise ValueError("dt is required when the CSV has no time column.")
        t = np.arange(len(df)) * dt
    else:
        tcol = df.columns[0] if time_col is None else (df.columns[time_col] if isinstance(time_col, int) else time_col)
        t = df[tcol].to_numpy(float) * _TIME_UNITS[time_unit]
    if len(t) < 2 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("The time axis must contain at least two finite, strictly increasing samples.")
    if dt is not None and time_col is not False and np.any(np.abs(np.diff(t) - dt) > 1e-3 * dt):
        raise ValueError("The time column spacing does not match dt within 0.1%.")

    if columns is None:
        columns = find_axis_columns(df.columns)
    elif not isinstance(columns, dict):
        groups = list(columns)
        if any(len(c) != 3 for c in groups):
            raise ValueError("Each waveform must have three columns in _X, _Y, _Z order.")
        columns = {str(c[0]): tuple(c) for c in groups}
    if select is not None:
        keep = select if callable(select) else (lambda lab, s=set(select): lab in s)
        columns = {k: v for k, v in columns.items() if keep(k)}
    if not columns:
        raise ValueError("No gradient columns found; gradient column names must end in "
                         "_X, _Y, and _Z.")
    for label, group in columns.items():
        if (len(group) != 3 or
                any(not isinstance(c, str) or not c.endswith(suffix)
                    for c, suffix in zip(group, ("_X", "_Y", "_Z")))):
            raise ValueError(f"Waveform {label!r} must have columns ending in "
                             "_X, _Y, _Z, in that order.")

    scale = _GRAD_UNITS[grad_unit]
    labels = list(columns)
    arrays = [df[list(columns[k])].to_numpy(float) * scale for k in labels]
    stacked = np.stack(arrays, axis=0)  # (n, N, 3)
    rf = df[rf_col].to_numpy(float) if rf_col is not None else None

    if dt is None:
        dt, flat = _uniform_time_axis(t, stacked.transpose(1, 0, 2).reshape(len(t), -1))
        if flat.shape[0] != len(t):
            stacked = flat.reshape(-1, len(labels), 3).transpose(1, 0, 2)
            if rf is not None:
                t_new = np.arange(t[0], t[-1] + 0.5 * dt, dt)
                rf = np.sign(np.interp(t_new, t, rf))
            t = np.arange(t[0], t[-1] + 0.5 * dt, dt)
    if t_start is not None or t_stop is not None:
        m = np.ones(len(t), bool)
        if t_start is not None:
            m &= t >= t_start
        if t_stop is not None:
            m &= t <= t_stop
        stacked = stacked[:, m]
        rf = rf[m] if rf is not None else None
    return SequenceSet(dt=dt, names=labels, gwf=stacked, rf=rf)


# ----------------------------------------------------------------------------------------------
# q-space helpers
# ----------------------------------------------------------------------------------------------
def cumulative_q(gwf, dt):
    """q(t_i) = gamma * int_0^{t_i} g dt (trapezoid rule), shape (N, 3), q[0] = 0."""
    q = np.zeros_like(gwf, dtype=float)
    q[1:] = GAMMA * dt * np.cumsum(0.5 * (gwf[1:] + gwf[:-1]), axis=0)
    return q


def _interp_rows(t_new, t, arr):
    return np.stack([np.interp(t_new, t, arr[:, k]) for k in range(arr.shape[1])], axis=1)


def effective_q(gwf, dt, t_exc, t180, t_end):
    """q_eff(t) for t in [t_exc, t_end] on a grid containing t_exc, all samples and t_end.

    The gradient is sign inverted after t180 so that q_eff is continuous at t180.
    Returns (t, q_eff) with t in seconds (same origin as the input array).
    """
    t_all = np.arange(gwf.shape[0]) * dt
    Q = cumulative_q(gwf, dt)
    inside = t_all[(t_all > t_exc) & (t_all < t_end)]
    t = np.concatenate(([t_exc], inside, [t_end]))
    # t180 is added to the grid so the kink in q_eff is represented exactly
    if t_exc < t180 < t_end:
        t = np.unique(np.concatenate((t, [t180])))
    Qt = _interp_rows(t, t_all, Q)
    Q_exc = _interp_rows(np.array([t_exc]), t_all, Q)[0]
    Q_180 = _interp_rows(np.array([t180]), t_all, Q)[0]
    qp = Qt - Q_exc
    q = np.where((t > t180)[:, None], 2 * (Q_180 - Q_exc) - qp, qp)
    return t, q


def _integrate_outer(t, q):
    """Exact integral of q (x) q for piecewise linear q (3x3 matrix)."""
    h = np.diff(t)[:, None, None]
    a, b = q[:-1], q[1:]
    aa = a[:, :, None] * a[:, None, :]
    bb = b[:, :, None] * b[:, None, :]
    ab = a[:, :, None] * b[:, None, :]
    ba = b[:, :, None] * a[:, None, :]
    return np.sum(h * (2 * aa + 2 * bb + ab + ba) / 6.0, axis=0)


def btensor_to_vector(B):
    """3x3 -> (xx, yy, zz, sqrt2 xy, sqrt2 xz, sqrt2 yz), the convention of waveforms.get_b."""
    r2 = np.sqrt(2)
    return np.array([B[0, 0], B[1, 1], B[2, 2], r2 * B[0, 1], r2 * B[0, 2], r2 * B[1, 2]])


# ----------------------------------------------------------------------------------------------
# Timing detection
# ----------------------------------------------------------------------------------------------
@dataclass
class Timings:
    """Detected (or user supplied) time points, in seconds from the start of the array."""
    t_exc: float
    t180: float
    te: float
    slice_axis: int = 2
    info: dict = field(default_factory=dict)

    @property
    def TE(self):
        return self.te - self.t_exc


def _active_blocks(g, dt, t_start=None, thr_rel=1e-3, gap=0.3e-3):
    """Blocks (i0, i1) of activity of g, merging gaps shorter than `gap`.

    With `t_start` only the block starting there is returned.
    """
    act = np.abs(g) > thr_rel * np.max(np.abs(g))
    idx = np.flatnonzero(act)
    if t_start is not None:
        idx = idx[idx >= int(round(t_start / dt))]
    if idx.size == 0:
        raise ValueError("No slice gradient activity found (after t_slice_start).")
    ngap = max(1, int(round(gap / dt)))
    starts = np.concatenate(([0], np.flatnonzero(np.diff(idx) > ngap) + 1))
    ends = np.concatenate((starts[1:] - 1, [idx.size - 1]))
    blocks = [(int(idx[s]), int(idx[e])) for s, e in zip(starts, ends)]
    return blocks[:1] if t_start is not None else blocks


def detect_excitation_time(gwf, dt, slice_axis=2, t_slice_start=None, gap=0.3e-3, t_slice_end=None):
    """Time of spin excitation.

    Takes the first block of slice gradient activity (the one starting at `t_slice_start` if
    given; it may contain a pre-lobe, the excitation gradient and the rewinder) in which
    there is a time t_exc with int_{t_exc}^{end of block} g_slice dt = 0, i.e. the excitation
    gradient plus rewinder leave no net dephasing from t_exc. Blocks without such a point
    (e.g. a lone spoiler before the excitation) are skipped. `t_slice_end` (end of the
    rewinder) is needed when diffusion gradients follow the rewinder without a gap; it is
    not needed when a b0 reference is used in :func:`compute_b_set`.
    """
    g = gwf[:, slice_axis]
    for i0, i1 in _active_blocks(g, dt, t_slice_start, gap=gap):
        if t_slice_end is not None:
            i1 = min(i1, int(round(t_slice_end / dt)))
            if i1 <= i0:
                continue
        seg = g[i0 : i1 + 1]
        # R[k] = integral from sample k to the end of the block (trapezoid)
        inc = 0.5 * (seg[1:] + seg[:-1]) * dt
        R = np.concatenate((np.cumsum(inc[::-1])[::-1], [0.0]))[:-1]
        sgn = np.sign(R[0]) if R.size else 0
        cross = np.flatnonzero(np.sign(R) != sgn) if sgn != 0 else []
        if len(cross):
            k = cross[0]
            r0, r1 = R[k - 1], R[k]
            frac = r0 / (r0 - r1) if r0 != r1 else 0.0
            return (i0 + k - 1 + frac) * dt, {"slice_block": (i0 * dt, i1 * dt)}
    raise ValueError("Could not find an excitation + rewinder block; give t_slice_start or t_exc.")


def t180_from_rf(rf, dt):
    """Time of the first 1 -> -1 transition of the RF marker array (interpolated)."""
    rf = np.asarray(rf, float)
    idx = np.flatnonzero((rf[:-1] > 0) & (rf[1:] < 0))
    if idx.size == 0:
        raise ValueError("No 1 -> -1 transition in the RF array.")
    i = idx[0]
    return (i + rf[i] / (rf[i] - rf[i + 1])) * dt


def _q_zero_candidates(gwf, dt, t_exc, slice_axis, t_prep_end=None):
    """Times where cumulative slice q (from t_exc) equals half of its value at `t_prep_end`.

    q_eff,slice(TE) = 0 requires Q(t180) = Q(TE) / 2 (Q measured from t_exc).
    """
    t_all = np.arange(gwf.shape[0]) * dt
    g = gwf[:, slice_axis]
    Q = cumulative_q(gwf[:, [slice_axis]], dt)[:, 0]
    if t_prep_end is None:
        nz = np.flatnonzero(np.abs(g) > 1e-3 * np.max(np.abs(g)))
        t_prep_end = t_all[nz[-1]]
    Q0 = np.interp(t_exc, t_all, Q)
    Qe = np.interp(t_prep_end, t_all, Q) - Q0
    f = Q - Q0 - 0.5 * Qe
    sel = (t_all >= t_exc) & (t_all <= t_prep_end)
    ii = np.flatnonzero(sel[:-1] & sel[1:] & (np.sign(f[:-1]) != np.sign(f[1:])) & (f[:-1] != f[1:]))
    cands = []
    for i in ii:
        cands.append((i + f[i] / (f[i] - f[i + 1])) * dt)
    return np.array(cands)


def refine_te(gwf, dt, t_exc, t180, te0, window=1e-3):
    """Time within te0 +- window where |q_eff| (all axes) is minimal; returns (te, |q|)."""
    t_all = np.arange(gwf.shape[0]) * dt
    lo, hi = max(te0 - window, t180 + dt), min(te0 + window, t_all[-1])
    Q = cumulative_q(gwf, dt)
    Q_exc = _interp_rows(np.array([t_exc]), t_all, Q)[0]
    Q_180 = _interp_rows(np.array([t180]), t_all, Q)[0]
    m = (t_all >= lo) & (t_all <= hi)
    if not m.any():
        return te0, np.inf
    q = 2 * (Q_180 - Q_exc) - (Q[m] - Q_exc)
    n = np.linalg.norm(q, axis=1)
    k = int(np.argmin(n))
    return t_all[m][k], n[k]


def detect_timings(gwf, dt, slice_axis=2, t_slice_start=None, t_exc=None, t180=None, te=None,
                   rf=None, te_window=1e-3, t_prep_end=None, gap=0.3e-3, t_slice_end=None):
    """Determine t_exc, t180 and TE for one waveform (N, 3).

    Anything given explicitly (t_exc, t180, te in seconds from array start) is used as is.
    `rf` is an optional 1 / -1 marker array used to find t180. `t_slice_start` is the time where
    the slice-excitation gradient starts (only needed if there is earlier slice-axis activity).
    `te_window` is the half width of the search for the q = 0 echo around t180 + (t180 - t_exc).
    """
    info = {}
    if t_exc is None:
        t_exc, i = detect_excitation_time(gwf, dt, slice_axis, t_slice_start, gap, t_slice_end)
        info.update(i)
    if t180 is None:
        if rf is not None:
            t180 = t180_from_rf(rf, dt)
            info["t180_source"] = "rf"
        else:
            cands = _q_zero_candidates(gwf, dt, t_exc, slice_axis, t_prep_end)
            if cands.size == 0:
                raise ValueError("No t180 candidate found; supply t180 or an RF marker array.")
            scores = []
            for c in cands:
                te_c = 2 * c - t_exc
                if te_c > (gwf.shape[0] - 1) * dt:
                    scores.append(np.inf)
                    continue
                scores.append(refine_te(gwf, dt, t_exc, c, te_c, te_window)[1])
            t180 = float(cands[int(np.argmin(scores))])
            info["t180_source"] = "slice-q zero, scored by |q(TE)|"
            info["t180_candidates"] = cands
            info["t180_scores"] = np.array(scores)
    if te is None:
        te0 = 2 * t180 - t_exc
        te, _ = refine_te(gwf, dt, t_exc, t180, te0, te_window)
        t_all = np.arange(gwf.shape[0]) * dt
        lo = max(te0 - te_window, t180 + dt)
        hi = min(te0 + te_window, t_all[-1])
        first = np.searchsorted(t_all, lo)
        last = np.searchsorted(t_all, hi, side="right") - 1
        if first > last:
            warnings.warn("No samples in the echo search window; supply te explicitly.",
                          stacklevel=2)
        elif te == t_all[first] or te == t_all[last]:
            warnings.warn("The echo search reached a window boundary; verify te.",
                          stacklevel=2)
        info["te_source"] = "min |q| near 2*t180 - t_exc"
    info["te_nominal"] = 2 * t180 - t_exc
    return Timings(t_exc=float(t_exc), t180=float(t180), te=float(te), slice_axis=slice_axis, info=info)


# ----------------------------------------------------------------------------------------------
# b-value / b-tensor
# ----------------------------------------------------------------------------------------------
@dataclass
class BResult:
    B: np.ndarray            # total b-tensor (3x3), s/m^2
    timings: Timings
    q_end: np.ndarray = None   # q_eff at TE (rad/m); ~0 for a sane echo

    @property
    def b(self):
        return float(np.trace(self.B))

    def bvec6(self):
        return btensor_to_vector(self.B)


def compute_b(gwf, dt, timings=None, *, timing_tolerance=1e-3, q_tolerance=100.0,
              warning_label=None, **detect_kwargs):
    """b-tensor of one waveform (N, 3) in T/m, Eq. (2) of the paper.

    Args:
        gwf: gradient array (N, 3) in T/m (all gradients, diffusion + imaging).
        dt: dwell time in s.
        timings: a :class:`Timings`; auto-detected from `gwf` (see :func:`detect_timings`,
            kwargs are forwarded) when None.
        timing_tolerance: maximum echo asymmetry in seconds before warning.
        q_tolerance: maximum residual |q| at the echo in rad/m before warning.
        warning_label: optional waveform name included in warnings.
    """
    if "gwf_ref" in detect_kwargs:
        raise TypeError("compute_b no longer accepts gwf_ref or decomposes the b-tensor.")
    if not np.isfinite(timing_tolerance) or timing_tolerance < 0:
        raise ValueError("timing_tolerance must be finite and non-negative.")
    if not np.isfinite(q_tolerance) or q_tolerance < 0:
        raise ValueError("q_tolerance must be finite and non-negative.")
    gwf = np.asarray(gwf, float)
    if timings is None:
        timings = detect_timings(gwf, dt, **detect_kwargs)
    t, q = effective_q(gwf, dt, timings.t_exc, timings.t180, timings.te)
    prefix = f"Waveform {warning_label!r}: " if warning_label is not None else ""
    asymmetry = abs(timings.te - 2 * timings.t180 + timings.t_exc)
    if asymmetry > timing_tolerance:
        warnings.warn(f"{prefix}echo timing differs from a symmetric spin echo by "
                      f"{asymmetry * 1e3:.3f} ms (tolerance {timing_tolerance * 1e3:.3f} ms).",
                      stacklevel=2)
    q_norm = np.linalg.norm(q[-1])
    if q_norm > q_tolerance:
        warnings.warn(f"{prefix}residual |q| at TE is {q_norm:.3f} rad/m "
                      f"(tolerance {q_tolerance:.3f} rad/m); verify the timings and waveform.",
                      stacklevel=2)
    return BResult(B=_integrate_outer(t, q), timings=timings, q_end=q[-1])


def compute_b_set(seq, reference=None, timings_from="auto", *, timing_tolerance=1e-3,
                  q_tolerance=100.0, **detect_kwargs):
    """Compute b for every waveform of a :class:`SequenceSet`.

    Args:
        seq: SequenceSet.
        reference: label / index of a waveform (typically a b0) used for timing detection.
        timings_from: 'each' detects t_exc, t180 and TE for every waveform; 'reference_exc'
            takes only t_exc from the reference (t180/TE per waveform); 'reference' reuses all
            timings of the reference (or of the first waveform) for every waveform; 'auto'
            (default) is 'reference_exc' if a reference is given, else 'each'.
        timing_tolerance: maximum echo asymmetry in seconds before warning.
        q_tolerance: maximum residual |q| at the echo in rad/m before warning.
        detect_kwargs: forwarded to :func:`detect_timings` (slice_axis, t_slice_start, t_exc,
            t180, te, rf, ...). If the SequenceSet has an `rf` marker it is used automatically.

    Returns:
        list of BResult in the order of ``seq.names``.
    """
    if "rf" not in detect_kwargs and seq.rf is not None:
        detect_kwargs["rf"] = seq.rf
    ref_idx = None
    if reference is not None:
        ref_idx = seq.names.index(reference) if isinstance(reference, str) else int(reference)
    gref = seq.gwf[ref_idx] if ref_idx is not None else None
    if timings_from == "auto":
        timings_from = "reference_exc" if ref_idx is not None else "each"

    shared = None
    if timings_from == "reference":
        shared = detect_timings(gref if gref is not None else seq.gwf[0], seq.dt, **detect_kwargs)
        return [compute_b(g, seq.dt, timings=shared, timing_tolerance=timing_tolerance,
                          q_tolerance=q_tolerance, warning_label=seq.names[i])
                for i, g in enumerate(seq.gwf)]
    if timings_from == "reference_exc" and detect_kwargs.get("t_exc") is None:
        # diffusion lobes often follow the rewinder directly, so t_exc is taken from the reference
        kw = {k: v for k, v in detect_kwargs.items() if k in ("slice_axis", "t_slice_start", "gap", "t_slice_end")}
        detect_kwargs["t_exc"] = detect_excitation_time(gref, seq.dt, **kw)[0]
    elif timings_from not in ("each", "reference_exc"):
        raise ValueError("timings_from must be 'auto', 'each', 'reference_exc' or 'reference'.")
    return [compute_b(g, seq.dt, timing_tolerance=timing_tolerance, q_tolerance=q_tolerance,
                      warning_label=seq.names[i], **detect_kwargs)
            for i, g in enumerate(seq.gwf)]


def results_to_arrays(results, bunit="s/mm2"):
    """(bvals (n,), btensors (n, 6)) in the requested unit, ready for the dMRI_io writers."""
    s = _B_UNITS[bunit]
    bvals = np.array([r.b for r in results]) * s
    btens = np.array([r.bvec6() for r in results]) * s
    return bvals, btens


def export_b_values(results, path, fname, bunit="s/mm2"):
    """Write a .bval file (via dMRI_io.write_array_to_bval)."""
    from . import dMRI_io
    bvals, _ = results_to_arrays(results, bunit)
    dMRI_io.write_array_to_bval(bvals, path, fname)


def export_b_tensors(results, path, fname, bunit="s/mm2"):
    """Write a .btens file (via dMRI_io.write_array_to_btens), rows = xx yy zz sqrt2xy sqrt2xz sqrt2yz."""
    from . import dMRI_io
    _, btens = results_to_arrays(results, bunit)
    dMRI_io.write_array_to_btens(btens, path, fname)


def results_to_dataframe(seq_or_names, results, bunit="s/mm2"):
    """Summary table (b, tensor elements, timings in ms) of a set of results."""
    names = seq_or_names.names if hasattr(seq_or_names, "names") else list(seq_or_names)
    s = _B_UNITS[bunit]
    rows = []
    for n, r in zip(names, results):
        row = {"name": n, "b": r.b * s}
        row.update({k: v * s for k, v in zip(["Bxx", "Byy", "Bzz", "Bxy", "Bxz", "Byz"],
                                             [r.B[0, 0], r.B[1, 1], r.B[2, 2], r.B[0, 1], r.B[0, 2], r.B[1, 2]])})
        row.update({"t_exc_ms": r.timings.t_exc * 1e3, "t180_ms": r.timings.t180 * 1e3,
                    "te_ms": r.timings.te * 1e3, "TE_ms": r.timings.TE * 1e3})
        rows.append(row)
    return pd.DataFrame(rows)


def plot_timings(gwf, dt, timings, ax=None, grad_unit_scale=1e3, labels=("x", "y", "z")):
    """Plot gradients (mT/m) with t_exc, t180 and TE marked, plus the norm of q_eff (rad/m)."""
    import matplotlib.pyplot as plt
    t = np.arange(gwf.shape[0]) * dt * 1e3
    if ax is None:
        _, ax = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    for k, lab in enumerate(labels):
        ax[0].plot(t, gwf[:, k] * grad_unit_scale, lw=0.8, label=lab)
    tq, q = effective_q(gwf, dt, timings.t_exc, timings.t180, timings.te)
    ax[1].plot(tq * 1e3, np.linalg.norm(q, axis=1), "k", lw=0.8)
    ax[0].set_ylabel("g (mT/m)")
    ax[1].set_ylabel("|q_eff| (rad/m)")
    ax[1].set_xlabel("t (ms)")
    for a in ax:
        for tt, c in ((timings.t_exc, "g"), (timings.t180, "r"), (timings.te, "m")):
            a.axvline(tt * 1e3, color=c, ls="--", lw=0.8)
    ax[0].legend(loc="upper left")
    return ax
