"""Demo: b-value / b-tensor (incl. imaging gradients and cross terms) from a sequence CSV."""
import numpy as np
import matplotlib.pyplot as plt

from dMRItools import bvalue_from_sequence as bs

csv = "mpf_3T_ingenia_1slice_Norev_z_1p5_1p5_3_6.4us.csv"
csv = "mpf_3T_ingenia_1slice_rev_z_directions_6.4us.csv"
csv = "mpf_3T_ingenia_1slice_Norev_z_directions_6.4us.csv"

# Columns are auto-grouped as <name>_M / _P / _S -> x / y / z. They can also be given explicitly:
#   columns={"b500_dir1": ("b500_dir1_M", "b500_dir1_P", "b500_dir1_S")}
# time_col / time_unit / grad_unit describe the file (here t_us in us, gradients in mT/m).
seq = bs.load_sequence_csv(csv, time_col="t_us", time_unit="us", grad_unit="mT/m")

# The b0 acquisition contains only imaging gradients. Using it as `reference` gives the
# excitation time and enables the split B = B_img + B_diff + B_cross.
# Other inputs if the auto-detection needs help (all in seconds from the array start):
#   slice_axis=2, t_slice_start=..., t_slice_end=..., t_exc=..., t180=..., te=...,
#   rf=<array of 1 / -1 around the 180 pulse>
results = bs.compute_b_set(seq, reference="b0_pol1")

df = bs.results_to_dataframe(seq, results)
print(df[["name", "b", "b_img", "b_diff", "b_cross", "t_exc_ms", "t180_ms", "te_ms"]].round(3))

# Check the timings visually: |q_eff| should be ~0 at the 180 slice-select centre and at TE
i = seq.names.index("b500_dir1")
bs.plot_timings(seq.gwf[i], seq.dt, results[i].timings)
plt.show()

# Export in the format of dMRI_io (.bval / .btens), b in s/mm2
bs.export_b_values(results, ".", "demo")
bs.export_b_tensors(results, ".", "demo")
