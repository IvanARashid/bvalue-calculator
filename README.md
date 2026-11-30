# AI declaration
This b-value calculator was developed with AI assistance, based on the original code
I wrote for the manuscript cited below. The original code was 100% human for research purposes.

# b-value calculator

Calculate diffusion MRI b-values and b-tensors from sampled gradient waveforms.
The calculator is intended for single-refocused spin-echo sequences.
The calculation includes all supplied gradients between spin excitation and the
echo, including imaging gradients and their cross-terms with diffusion gradients.
It follows Eq. (2) of the paper cited below:

```
q(t) = gamma * integral(g_eff(t') dt')
B    = integral(q(t) outer q(t) dt)
b    = trace(B)
```

The effective gradient changes sign at the 180-degree refocusing pulse. The
input should contain the complete relevant gradient waveform through the echo;
the calculation cannot include gradients missing from the input.

## Installation

From the repository root, install the Python dependencies:

```sh
python -m pip install -r requirements.txt
```

The new calculator uses NumPy and pandas; its optional plotting helper uses
Matplotlib. SciPy is also included for the older `dMRItools/waveforms.py` tools,
which are not distributed with this repository.

## Calculating from a CSV

### CSV structure

Use [the CSV template](examples/sequence_template.csv) as a starting point.
It contains only zeros and is **not a real acquisition**. Replace the gradient
values and extend the rows to cover the full sequence; do not use its zero
waveforms to estimate timing or interpret a b-value.

Create a comma-separated file with a header row and one row per time sample:

```csv
t_us,b0_1_X,b0_1_Y,b0_1_Z,b500_dir1_X,b500_dir1_Y,b500_dir1_Z
0,0,0,0,0,0,0
6.4,0,0,0,0,0,0
12.8,0,0,0,0,0,0
```

- The leftmost column is time; here `t_us` is in microseconds, with a 6.4 µs
  spacing. Use a strictly increasing, uniformly sampled time axis with at least
  two rows, and set `time_unit` and `dt` to match your data. I recommend using the time spacing your vendor uses.
- Each waveform has three numeric gradient columns with a common label and
  **uppercase** `_X`, `_Y`, and `_Z` suffixes. Every row contains the
  simultaneous gradient amplitudes at that time, in the chosen `grad_unit`;
  use zero where an axis has no gradient. All waveforms share the time axis.
- A waveform is one acquisition's complete X/Y/Z gradient history, not separate
  diffusion and imaging contributions. Include all relevant gradients from
  excitation through the echo, and include earlier samples if needed to identify
  excitation. Data outside that interval may also be present.
- Add or remove complete X/Y/Z groups for different b-values, directions, or b0
  acquisitions. Labels such as `b0_1`, `b0_2`, and `b500_dir1` are examples;
  their prefixes are not used to calculate the b-value. A b0 reference is
  optional and must be present in the file if selected.

The template can be loaded and processed with **illustrative, explicitly
supplied** timings (the result is zero, because every gradient is zero):

```python
from dMRItools import bvalue_from_sequence as bs

seq = bs.load_sequence_csv(
    "examples/sequence_template.csv", time_col="t_us",
    time_unit="us", grad_unit="mT/m", dt=6.4e-6,
)
results = bs.compute_b_set(seq, t_exc=6.4e-6, t180=25.6e-6, te=44.8e-6)
```

These illustrative times are seconds from the first row, not measurements.
For real data, supply actual timing information or verify the automatic
detection as described below.

### Loading and calculating

For example, with a real CSV and a matching imaging-only b0 waveform:

```python
from dMRItools import bvalue_from_sequence as bs

seq = bs.load_sequence_csv(
    "path/to/gradient_waveforms.csv",
    time_col="t_us",
    time_unit="us",
    grad_unit="mT/m",
    dt=6.4e-6,  # dwell time in seconds; change to match your data
)
results = bs.compute_b_set(seq, reference="b0_1")

print(bs.results_to_dataframe(seq, results))
bvals, btensors = bs.results_to_arrays(results)  # s/mm²
bs.export_b_values(results, ".", "results")       # results.bval
bs.export_b_tensors(results, ".", "results")      # results.btens
```

Replace the filename and reference label with those in your data. Columns are
automatically grouped by their common prefix, or may be selected explicitly with
`columns={"label": ("first_X", "first_Y", "first_Z")}`. Explicit selections
must also use the required suffixes in x, y, z order. Rename input columns as
needed before loading. The CSV loader accepts time units `s`, `ms`, or `us` and
gradient units `T/m`, `mT/m`, or `uT/m`. Set `dt` to the dwell time in seconds
(for example, `4e-6`, `6.4e-6`, or `10e-6`). If the CSV has a time column,
its sample spacing must match `dt` within 0.1%. You can omit `dt` to infer it
from the time column. If there is no time column, use `time_col=False` and
provide `dt`; the first sample is then at time zero. Waveforms from different
sources can be used if their columns, units, and timing information are
specified correctly. Times supplied for the calculation are relative to the
first loaded sample, even if the CSV time column starts at a nonzero value.

For arrays, `compute_b(gwf, dt, ...)` accepts an `(n_samples, 3)` array in
T/m and a dwell time in seconds. Its `B` matrix and `b` value are in s/m²;
`results_to_arrays` and the export functions default to s/mm². The six tensor
components in `.btens` are ordered `xx yy zz sqrt(2)*xy sqrt(2)*xz sqrt(2)*yz`
in the input axis frame.

Each reported b-value and b-tensor is computed from the full supplied waveform,
including imaging gradients and cross-terms. The calculator does not report
separate imaging, diffusion, or cross-term contributions. A b0 waveform is
reported as its own total b-value.

## Timing and validation

The calculator can estimate the excitation, refocusing, and echo times.
Alternatively, pass `t_exc`, `t180`, and `te` in seconds from the start of the
loaded array to `compute_b` or `compute_b_set`. You can also supply an RF
marker array (`rf`, positive before and negative after refocusing) or help
identify the excitation block with `t_slice_start` and `t_slice_end`. When
using an imaging-only reference, `compute_b_set` uses it to estimate excitation
time by default.

Automatic timing detection relies on assumptions about gradient balance and a
roughly symmetric echo; it may not identify the correct events for every
sequence. Check the detected timings against the sequence and inspect
`result.q_end` and `bs.plot_timings(...)`. Supply known timings explicitly
when detection is ambiguous. `te` is the echo time measured from the beginning
of the array, whereas `result.timings.TE` is measured from excitation.

The calculator warns when the echo differs from `2 * t180 - t_exc` by more
than 1 ms, when the echo search reaches its window boundary or contains no
samples, or when residual
`|q|` at the echo exceeds 100 rad/m. The latter is a provisional threshold:
the provided sample waveforms have residuals below approximately 7.1 rad/m,
but acceptable residuals depend on the acquisition and application. Set
`timing_tolerance` (seconds) and `q_tolerance` (rad/m) on `compute_b` or
`compute_b_set` to adjust the warning limits; both must be finite and
non-negative. Because the automatic echo search is centered on the symmetric
time, the asymmetry warning is not an independent check of an automatically
detected echo. Warnings do not invalidate or correct the result, and a
symmetric echo is not proof of correct timing.

See `demo_bvalue_from_sequence.py` for a complete example. Supply a compatible
CSV and adjust the path and waveform labels before running it. The
`gradient-arrays/` directory is Git-ignored and not included in the repository.

## Citation

If you use this software, please cite:

Rashid IA, Szczepankiewicz F, Gunnlaugsson A, Olsson LE, Brynolfsson P.
Effect of inaccurate b-values from imaging gradients on intravoxel incoherent
motion. *Magnetic Resonance in Medicine*. 2025;94(4):1514-1528.
[doi:10.1002/mrm.30579](https://doi.org/10.1002/mrm.30579).

Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff).

## License

This project is distributed under the [BSD 3-Clause License](LICENSE).
