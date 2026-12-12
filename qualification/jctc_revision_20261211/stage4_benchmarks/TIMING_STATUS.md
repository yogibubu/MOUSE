# Controlled timing campaigns

The 60 derivative measurements and 288 ground-state measurements have finished
on MAC-STUDIO. Retained MOUSE measurements and derivative measurements were not
restarted when the tblite temperature-unit error was corrected. The original
144 tblite measurements are invalid; their source and invalidation record are
preserved separately. tblite receives k_B T in hartree for the intended 300 K.

The derivative measurements are included in the manuscript. Their numerical
results agree across thread counts to roundoff. Additional threads do not
accelerate the small derivative examples.

The new ground-state measurements are not yet included as qualified timing
comparisons in the manuscript. At nominal accuracy=1, the largest cross-code
differences occur for Gly64: about 2.55e-4 hartree in energy and 1.08e-4
hartree/bohr in a gradient component. Tightening SCC thresholds, selecting
diagonalization instead of the automatic density route, and removing finite
temperature do not remove the energy difference in the diagnostic controls.
These facts are retained without attributing them to a cause that has not
been established. No strict numerical-equivalence claim is made for those
measurements. Raw data and executable/source fingerprints remain available.
