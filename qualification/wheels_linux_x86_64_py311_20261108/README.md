# MOUSE — Oracle Linux x86_64 / CPython 3.11

The isolated source build produced 19 internal wheels. Dependency consistency,
18 package imports, five native extensions and all three bundled scientific
examples passed. Water geometry optimization converged in four accepted steps.
All 34 synthetic installer/provenance tests also passed on the compute host.

`evidence.json` retains the original tested source/build/wheel hashes and target
scope. A duplicate packaging invocation subsequently replaced the wheel ZIPs;
the original wheel archives are no longer retained. No completed calculation
was repeated: `retained-payload-equivalence.json` independently verifies every
non-RECORD entry in all 19 retained wheels against the untouched, tested installed
environment, including native binaries, metadata, Python and resources. It binds
the new archive hashes separately. Original qualification records are unchanged.

These are native Linux x86_64 wheels for this target, not a manylinux compliance
claim or an offline bundle of external dependencies. No general scientific
accuracy, all-platform release, push or publication is implied. Historical macOS
evidence keeps its original tool hashes. Use dedicated environments for MOUSE
and each LINK profile; equal version labels do not guarantee equal source trees.
