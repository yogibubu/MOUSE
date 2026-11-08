# Selective source maintenance

`source_provenance.py` is a standard-library filesystem tool. It never imports
MATRIX, builds wheels, copies sources, submits jobs or publishes anything.
`SOURCE_RECORD.json` and `RELEASE_RECORD.json` remain historical export/release
evidence. `SELECTIVE_SOURCE_RECORD.json` records the current 18 bundled package
working trees and the corresponding packages in an explicitly supplied main
checkout. A Git HEAD identifies context; per-file SHA-256 hashes identify actual
bytes, including dirty/untracked source changes. The reference snapshot was dirty;
it must not be described as the contents of its HEAD commit alone.

Only package trees are inventoried: source, build metadata, bundled tests and
runtime data. Generated caches, build/dist directories, native binaries and
archives are excluded by the policy in the script. Runtime data such as NPZ
tables are hashed, not copied. Root installer/tools, manuscripts, calculation
outputs, wheel contents and external dependencies are outside this inventory.
This is a source baseline, not a complete release manifest or compatibility proof.

## Inspect and check

From the MOUSE source root:

```sh
python3 tools/source_provenance.py check
python3 tools/source_provenance.py status
python3 tools/source_provenance.py check --reference "$REFERENCE_CHECKOUT"
python3 tools/source_provenance.py compare --select packages/matrix-link/pyproject.toml
python3 tools/source_provenance.py compare --reference "$REFERENCE_CHECKOUT" \
  --select packages/matrix-link/pyproject.toml
```

Set `REFERENCE_CHECKOUT` explicitly to the intended reference checkout.
Without `--reference`, `check` needs neither Git nor the parent repository and
verifies the bundled inventory, component membership and historical record hash.
With it, reference drift is checked separately. `compare` uses current bundled
bytes against recorded reference bytes unless an explicit current reference is
given. It reports identical, diverged, local-only and reference-only files. Its
success exit code means comparison completed; differences are not compatibility.
`check` exits 1 for drift, 2 for invalid/missing input, and 0 for matching sources.
Capture refuses to overwrite any existing record. Git-only commits do not fail
checks if the inventoried bytes are unchanged.

## Review a selective backport

1. Run `check` on both sides before reviewing. If either side has drifted, inspect
   it before proceeding; do not silently refresh the baseline.
2. Repeat `--select` for every intended relative source path. Save the comparison
   JSON in the review: it supplies exact current local/reference hashes and Git
   context. Review the actual diff, transitive imports, dependencies and callers.
   Reference-only files are candidates, not automatically required additions.
3. Record a decision for each selected path: retain local, merge selected hunks,
   add reference source, or defer. Record why and the compatibility checks/results.
   Preserve all local-only features unless their removal was explicitly approved.
   In particular, MOUSE's GFN2 DeltaSCF/ROKS developments are not obsolete just
   because they are absent from main. No package-wide replacement is authorized
   by this inventory. Recheck both hashes immediately before applying a decision.
4. Run relevant parent and MOUSE regressions on a verified compute host. A changed
   dependency declaration needs clean-environment installation checks as well.
5. Capture the resulting reviewed trees to a **new** file, inspect its diff against
   the old baseline, then deliberately replace the baseline through the normal
   review process. Never edit historical source/release records to imply new tests.

```sh
python3 tools/source_provenance.py capture --reference "$REFERENCE_CHECKOUT" \
  --record SELECTIVE_SOURCE_RECORD.review.json
```

No scientific engine backports were made for point 5: the current divergence has
not been qualified as safe to replace. `tools/build_wheels.py` now runs the local
baseline check before pip. A source install uses current bundled packages;
`install.py --offline` deliberately selects the existing wheel release. That
offline release may predate current sources. Provenance checking does not rebuild
or certify its wheels. Current-source freeze qualification remains incomplete.

## Validation on MAC-STUDIO

Verify the physical host first (ComputerName alone is not sufficient):

```sh
scutil --get ComputerName
sysctl -n hw.model
system_profiler SPHardwareDataType
```

Confirm the hardware is MAC-STUDIO, not a MacBook, before any calculations/builds.
From the transferred MOUSE checkout run the narrow synthetic regressions:

```sh
python3 -m unittest discover -s tools/tests -v
python3 tools/source_provenance.py check
```

These tests use tiny temporary filesystem fixtures and mocked pip/Git metadata;
they do not install dependencies or evaluate molecules. The parent snapshot
campaign is separate and must run on verified MAC-STUDIO/Oracle using its frozen
test setup. Before any future engine backport, require the relevant LINK/SMITH/
APOC/GFN2 tests from that snapshot plus MOUSE's feature-specific qualification
(including DeltaSCF/ROKS where touched). Neither those scientific results nor
current-source clean installs/platform builds are claimed by this change.

The same tool can inspect the historical v1 conservative status records:
`python3 tools/source_provenance.py status --root "$PROJECT_CHECKOUT"`.
It rejects a standalone claim inconsistent with package/installer layout and
rejects a freeze qualification claim; it does not act as a release certifier.
LINK projects now use `matrix.link.distribution-status.v2`, pointing to their
separate `standalone/` exports and hash-bound installed qualification evidence.
Those newer records are outside this v1 status check; use each export's
`install.py --verify-only` and its `qualification-evidence.json` instead.

## Linux target qualification

After verifying the remote compute host identity, Linux x86_64 / Python 3.11
can use the same source/build-record/payload checks and three bundled examples:

```sh
python tools/build_wheels.py
python tools/qualify_wheels.py --wheelhouse dist/wheels --output qualification-linux \
  --expected-linux-host VERIFIED_HOSTNAME
```

The explicit hostname must match the executing Linux host; omitting this option
still requires the physically verified Mac Studio target. Use isolated source
copies and new output directories on the compute host, never on a laptop.
Historical macOS evidence retains its original tool/source hashes; adding Linux
support does not retroactively requalify old wheels against changed tools.
