"""Applica la stessa modifica al baseline di produzione e all'overlay eseguito."""
from pathlib import Path
import sys
package=Path(sys.argv[1])
p=package/'density_solver.py';s=p.read_text()
s=s.replace('        self.iterative_refinement = False','        self.cpu_predictor = None\n        self.iterative_refinement = False',1)
marker='''        if self.symmetry_adapter is None:
            if self.direct_generalized:
                actual_backend = "native-lapack"'''
assert marker in s
s=s.replace(marker,'''        prediction = (self.cpu_predictor.predict(fock)
                      if self.cpu_predictor is not None else None)
        if prediction is not None:
            energies, coefficients = prediction
            actual_backend = "lapack-fp32-predictor"
        elif self.symmetry_adapter is None:
            if self.direct_generalized:
                actual_backend = "native-lapack"''',1)
s=s.replace('''        self.canonical_solves += 1
        if self.iterative_refinement:''','''        if prediction is None:
            self.canonical_solves += 1
        if self.iterative_refinement and prediction is None:''',1)
s=s.replace('''        density = (coefficients * occupations) @ coefficients.T
        self.last_solver = "diagonalization"
        return DensityBuildResult(''','''        density = (coefficients * occupations) @ coefficients.T
        self.last_solver = "diagonalization" if prediction is None else "fp32-predictor"
        return DensityBuildResult(''',1)
p.write_text(s)
p=package/'calculator.py';s=p.read_text()
s=s.replace('from ._dense_commutator import DenseCommutatorWorkspace','from ._dense_commutator import DenseCommutatorWorkspace\nfrom ._cpu_scc_predictor import DenseSCCPredictor',1)
marker='''        current_scc_energy = (
            float(native_final_energy)''';assert marker in s
s=s.replace(marker,'''        cpu_predictor = None
        if (not _mps_retry and mps_request == "cpu" and not can_restart
                and cold_direct_eligible and len(overlap) <= 4096
                and domains is None and native_scf_fused
                and self.multiplicity == 1 and self.charge == 0
                and self.alpb_parameters is None and not self.nn_enabled
                and not len(self.point_charges_electron)
                and self.temperature_kelvin == 300.0
                and active_density_policy.mixed_precision
                and self.maximum_scf_iterations > 2
                and DenseSCCPredictor.available()):
            cpu_predictor = DenseSCCPredictor(
                overlap, min(8, self.maximum_scf_iterations - 2),
            )
            density_builder.cpu_predictor = cpu_predictor
            self.last_accelerator_report = cpu_predictor.report()
            self.last_accelerator_report["accepted_predictor"] = True
        current_scc_energy = (
            float(native_final_energy)''',1)
marker='''            error = commutator.evaluate(fock, density)''';assert marker in s
s=s.replace(marker,'''            if cpu_predictor is not None and cpu_predictor.begin_cycle(
                convergence_residuals[-1] if convergence_residuals else None
            ):
                # La rifinitura FP64 ricostruisce un sottospazio Pulay
                # indipendente dagli errori di arrotondamento del predittore.
                fock_history.clear()
                error_history.clear()
                density_output_history.clear()
                density_error_history.clear()
                dense_pulay = DensePulayWorkspace()
            error = commutator.evaluate(fock, density)''',1)
s=s.replace('''            certified_fixed_point = (
                convergence_residual < convergence_tolerance
            )''','''            certified_fixed_point = (
                density_build.solver != "fp32-predictor"
                and convergence_residual < convergence_tolerance
            )''',1)
s=s.replace('''            if (
                convergence_residual < convergence_tolerance
                and energy_residual < self.scf_energy_tolerance_hartree''','''            if (
                density_build.solver != "fp32-predictor"
                and convergence_residual < convergence_tolerance
                and energy_residual < self.scf_energy_tolerance_hartree''',1)
marker='''        if (not converged and self.last_accelerator_report is not None
                and self.last_accelerator_report.get("accepted_predictor")):''';assert marker in s
s=s.replace(marker,'''        if cpu_predictor is not None:
            self.last_accelerator_report = cpu_predictor.report(
                certified=converged and density_build.solver == "diagonalization",
            )
'''+marker.replace('and self.last_accelerator_report.get("accepted_predictor")', 'and (cpu_predictor is not None or self.last_accelerator_report.get("accepted_predictor"))'),1)
s=s.replace("            self.last_accelerator_report = report\n            if not isinstance(retry, float)", "            if cpu_predictor is not None:\n                report[\"final_fp64_certified\"] = getattr(retry, \"converged\", False)\n            self.last_accelerator_report = report\n            if not isinstance(retry, float)",1)
p.write_text(s)
