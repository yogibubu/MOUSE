# MOUSE 0.1.1

This revision incorporates the December 2026 changes to TDA and spin-flip response, exact-singlet construction, analytic derivatives and electronic convergence, together with the qualified dense-SCF performance changes and clearer English code comments. SEEKER remains a separate distribution.

The dense ALPB convergence correction is the implementation qualified in commit dc9ba578563da28aecce6709aba68abc92a09d0d. Its final convergence tolerances are unchanged; sparse DIIS is excluded from that correction. Seven molecular Hessian cases were checked in two nuclear directions at four displacement sizes, with every configuration space frozen at the central geometry.

The accompanying numerical records preserve the exact source identities used in each comparison. In particular, the original timing cohorts are not reassigned to this release, and release inclusion is not a claim that every historical calculation was rerun on v0.1.1. The current larger excited-state size series remains separately identified while it is in progress.

The scientific data archive is supplied separately from the software source archive. The GitHub–Zenodo integration archives the source release; the accompanying scientific data require their own verified deposited file. No DOI is asserted before the deposit is complete.
