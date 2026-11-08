# MOUSE internal wheels — macOS arm64 / CPython 3.12

Qualified on 8 November 2026, on a physically verified Mac Studio M3 Ultra.
The 19 current internal wheels occupy about 5.6 MiB. The local artifacts are in
`dist/wheels-macos-arm64-cp312-20261108/`; the older `dist/wheels/` release was not
replaced. No release archive, push or publication was made.

`evidence.json` contains exact wheel/source hashes, dependency versions and a
portable summary without private filesystem paths. Raw build and qualification
records remain on the compute host; their hashes are retained in this evidence.

Passed in a fresh virtual environment, without source-path or system-site
access: dependency consistency, all 18 package imports, five native extensions,
the ground-state/ALPB Hessian example, compact TDA derivatives, and the
ORACLE–SMITH–LINK water optimization (converged in four accepted steps).
All 33 synthetic maintenance, installer and attestation regressions also passed.
The qualifier checks the actual wheel payload and successful build record,
not just distribution versions.

To install the local internal wheels into a fresh CPython 3.12 environment:

```sh
python -m pip install dist/wheels-macos-arm64-cp312-20261108/*.whl
python -m pip check
```

Public third-party dependencies require network access. This directory is not
an offline wheelhouse. Reproduce exact external versions from `evidence.json`
if needed; no private repository is required. Other platforms/Python versions,
the full experimental scientific surface and overall source-freeze certification
are not covered by this target-specific qualification.

Keep each standalone in a dedicated environment. Current LINK and MOUSE may
carry different source branches with the same internal `matrix_*` names and
version labels; do not co-install them or infer parity from those labels.
