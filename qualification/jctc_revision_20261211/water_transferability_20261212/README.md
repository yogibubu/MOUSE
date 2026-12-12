# Independent hydration excitation shifts

MAC-STUDIO only. The driver verifies the host before importing numerical
modules. N-methylacetamide and pyridine are absent from the calibration.
Three frozen S66 contact geometries and the first three isolated-reference
singlets were specified before evaluation. Width scale 3 and donor/acceptor
ratio 2:1 remain fixed; no fitting is performed here.

The complete CAM-B3LYP/6-31+G(d) singlet TDA matrix is diagonalized explicitly.
All six references pass the original matrix-free action check on the three
tracked roots, with maximum residual 6.37e-12 hartree. SCF checkpoints are
preserved and reused. The initial iterative reference driver and its exact
provenance are retained as source_iterative_reference.py and
provenance_iterative_reference.json. The solver was changed after the
iteration limit prevented convergence of all twelve requested roots; the
current reference electronic operator is unchanged.

Five of nine predefined cross-model assignments pass the overlap >=0.70
and margin >=0.05 criteria in both native variants. Both successful and
unresolved matches are retained. The independent excitation-shift MAE
changes from 0.05372 to 0.03128 eV; three targets improve and two worsen.
The four unresolved targets are excluded from both accuracy statistics.

provenance.json and source_inventory.json document the executed source
version, PySCF version, frozen parameters and inputs. summary.json includes
all comparisons and six operator checks. Raw reference fields and SCF
checkpoints are retained in the manuscript revision data archive; they are
not duplicated in this code commit.
