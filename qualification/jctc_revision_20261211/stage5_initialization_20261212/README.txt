Startup optimization qualification — 12 December 2026

Hardware: Apple M3 Ultra, 32 CPU cores, 512 GiB RAM.
Operating system: macOS 27.0.1 (26A434).

Accepted changes:
- Load public GFN2 and numerical exports on request, preserving all 503 names,
  aliases and the historical function/submodule name collision.
- Load optional optimizers, spatial tools and executor pools only when used.
- Read checksum-verified preparsed GFN2 and D4 tables. The parameter objects
  and all 118 D4 reference models are identical to the original loaders.
- Reuse the pair-geometry engine for exactly the same covalent partitions.
- Use a bounded dense Pulay workspace, retaining unchanged coefficient guards.
- Adapt SCC damping using its actual convergence metric; final stopping
  tolerances and the independent energy safeguards are unchanged.
- Extend the full-spectrum CPU divide-and-conquer range, avoiding unnecessary
  accelerator-runtime discovery on hardware that cannot run that FP64 solver.

initialization_validation.json checks the exported API, exact parameter
objects, twelve identical covalent partitions and the numerical eigensolver.
matched_domain_qualification/ contains twelve strict energy-gradient checks
against tblite and two independent directional finite-difference checks.
derivative_regression/validation.json compares five TDA/spin-flip vacuum and
ALPB gradient/Hessian-action cases with the preceding qualified implementation.
production_source_validation.json verifies identical complete modules and
reproduces the same calculator transformations on the documented different
local and executed baselines. No whole-calculator baseline identity is inferred.

The native binary remains the original qualified Accelerate build, SHA-256
25d0205dd7e7d5ef7a33119757376d3ce6b4bbcf705e25dc4fb3ba4c530fc8c0.
OpenBLAS, different cold-start policies and alternative mixers were exploratory
probes. They were not adopted and are not publication timing evidence.

The final campaign retains three fresh-process replicas at thread limits
1/2/4/8 and five identical updates, with the original measurement boundaries.
Only the optimized MOUSE records are regenerated. The already valid tblite
energy-gradient-only and derivative timing records retain their original
executed versions. Interrupted/contended timing replicas are archived and
repeated; completed valid records are preserved.

Final verification, 13 December 2026: all 144 optimized MOUSE records are
complete; the last accepted replica finished on 12 December at 20:24 UTC.
final_timing_summary.json and final_timing_validation.json identify the
completed results. The 144 tblite references and 60 derivative records
retain their original execution identities. Contended replicas were repeated.
