# Controlled timing campaigns — completed 12 December 2026

The accepted comparison contains 144 MOUSE and 144 tblite energy-gradient-only
records, plus the 60 earlier derivative records. Hardware: Apple M3 Ultra,
32 CPU cores, 512 GiB RAM; operating system: macOS 27.0.1 (26A434).

The library workload now retains complete finite-molecule AES interactions
and matches the tblite 50-bohr pair and 25-bohr ATM domains. The domain fix is
commit 4039f08e06f397e99089b8d6276fe3dca974ae22. Twelve strict comparisons give
maximum energy/gradient differences 5.525e-9 Eh and 2.264e-8 Eh/bohr; two
independent directional finite-difference controls give a fine-step error
below 6.705e-11 Eh/bohr. All accepted SCF calculations converge.

The reference temperature is k_B*300 K in hartree. A public tblite TOML
configuration disables unrequested bond orders and molecular multipoles;
reference_postprocessing_validation.json proves unchanged energy and gradient.
Nominal accuracy=1 timing results are distinguished from strict accuracy=1e-4
controls; their maximum gradient difference is 1.073e-4 Eh/bohr.

Only MOUSE records in timings/ and tblite records in tblite_eg_timings/ form
the final comparison. Earlier tblite default-property records, invalid
high-temperature records, contended runs and pre-domain MOUSE records are
history, not final benchmark results. Three fresh processes per setting
and five prescribed updates are retained. The final epochs are serial;
no interleaved-order claim is made. First-evaluation, import/setup, update
and complete-process times have different measurement boundaries.

final_timing_summary.json identifies each accepted raw record by SHA-256;
final_timing_validation.json preserves source identity and qualification.
Relative performance depends on molecule, initialization, reuse and thread
setting. The paper and SI give hardware and OS rather than machine names.
