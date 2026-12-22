"""The code reproduces the results of the 2023 thesis from the measured data."""

from pathlib import Path

import numpy as np
import pytest

import lab_data
from simulate import X, Z, dephasing
from tomography import chi_from_kraus, linear_inversion, process_fidelity


@pytest.mark.parametrize("load", [
    lab_data.load_zz_gate, lab_data.load_teleportation, lab_data.load_teleportation_march,
])
def test_probabilities_add_up_to_one(load):
    p = load()
    assert p.min() >= 0
    assert np.allclose(p.sum(axis=-1), 1)


def test_teleportation_gives_the_process_matrix_of_the_thesis():
    # printed there with three decimals
    thesis = np.array([
        [0.994, -0.006 + 0.004j, -0.003 - 0.005j, -0.002 - 0.013j],
        [-0.006 - 0.004j, 0.004, 0.019 + 0.002j, -0.013 - 0.003j],
        [-0.003 + 0.005j, 0.019 - 0.002j, 0.002, -0.008 + 0.006j],
        [-0.002 + 0.013j, -0.013 + 0.003j, -0.008 - 0.006j, 0],
    ])
    assert np.allclose(linear_inversion(lab_data.load_teleportation()), thesis, atol=1e-3)


def test_march_run_is_close_to_a_z_gate():
    chi = linear_inversion(lab_data.load_teleportation_march())
    assert process_fidelity(chi, Z) == pytest.approx(0.89, abs=0.001)


def test_march_run_needs_the_two_superposition_states_exchanged():
    as_labelled = linear_inversion(lab_data.load_teleportation_march(exchange=False))
    assert np.linalg.eigvalsh(as_labelled).min() < -0.3


def test_zz_gate_gives_the_result_of_the_2023_script():
    # output of the original script for the same file, without its intermediate rounding
    original = np.loadtxt(Path(__file__).parent / "zz_gate_chi_2023_script.txt", dtype=complex)
    assert np.allclose(linear_inversion(lab_data.load_zz_gate()), original, atol=1e-9)


def test_zz_gate_has_the_four_eigenvalues_of_the_thesis():
    eigenvalues = np.linalg.eigvalsh(linear_inversion(lab_data.load_zz_gate()))[::-1]
    assert np.allclose(eigenvalues[:4], [0.314, 0.260, 0.228, 0.216], atol=1e-3)


def test_zz_gate_looks_like_a_bit_flip_that_lost_its_phase():
    flip = chi_from_kraus(dephasing(np.kron(X, X), 0.5))
    chi = linear_inversion(lab_data.load_zz_gate())
    assert np.allclose(np.diag(chi).real, np.diag(flip).real, atol=0.04)
