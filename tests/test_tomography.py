from pathlib import Path

import numpy as np
import pytest

import lab_data
from simulate import (
    CNOT, H, S, X, amplitude_damping, dephasing, depolarizing, ghz_circuit, measure, probabilities, zz_gate,
)
from tomography import (
    apply_process, chi_from_kraus, closest_unitary, design_matrix, linear_inversion, pauli_labels,
    process_fidelity, project_cptp,
)

DATA = Path(__file__).parent.parent / "data"


def random_channel(n, rank, seed):
    rng = np.random.default_rng(seed)
    d = 2**n
    a = rng.normal(size=(rank * d, d)) + 1j * rng.normal(size=(rank * d, d))
    return np.linalg.qr(a)[0].reshape(rank, d, d)


def trace_condition(chi):
    """sum_ab chi_ab P_b^dagger P_a, which must be the identity."""
    from tomography import n_qubits, pauli_strings
    p = pauli_strings(n_qubits(len(chi)))
    return np.einsum("ab,bnm,ank->mk", chi, p.conj(), p, optimize=True)


# ---------------------------------------------------------------- known process matrices


def test_chi_of_hadamard():
    # H = (X + Z) / sqrt(2)
    expected = np.zeros((4, 4))
    expected[np.ix_([1, 3], [1, 3])] = 0.5
    assert np.allclose(chi_from_kraus([H]), expected)


def test_chi_of_zz_gate():
    # exp(-i pi/4 ZZ) = (II - i ZZ) / sqrt(2)
    chi = chi_from_kraus([zz_gate()])
    zz = pauli_labels(2).index("ZZ")
    expected = np.zeros((16, 16), complex)
    expected[0, 0] = expected[zz, zz] = 0.5
    expected[0, zz], expected[zz, 0] = 0.5j, -0.5j
    assert np.allclose(chi, expected)


# --------------------------------------------------------------------- reconstruction


@pytest.mark.parametrize("n", [1, 2, 3])
def test_exact_probabilities_give_the_exact_process(n):
    kraus = random_channel(n, rank=3, seed=n)
    assert np.allclose(linear_inversion(probabilities(kraus)), chi_from_kraus(kraus))


@pytest.mark.parametrize("n", [1, 2])
def test_qubit_by_qubit_inversion_equals_inverting_the_full_matrix(n):
    p = measure(random_channel(n, 2, seed=5), shots=50, seed=5)
    full = np.linalg.lstsq(design_matrix(n), p.ravel(), rcond=None)[0].reshape(4**n, 4**n)
    assert np.allclose(linear_inversion(p), full)


@pytest.mark.parametrize("n", [1, 2])
def test_design_matrix_has_full_rank(n):
    assert design_matrix(n).shape == (24**n, 16**n)
    assert np.linalg.matrix_rank(design_matrix(n)) == 16**n


def test_linear_inversion_preserves_the_trace_even_with_noisy_data():
    chi = linear_inversion(measure([CNOT], shots=20, seed=0))
    assert np.allclose(trace_condition(chi), np.eye(4))


def test_error_falls_as_one_over_sqrt_shots():
    exact = chi_from_kraus([H])
    error = [np.mean([np.linalg.norm(linear_inversion(measure([H], shots, seed)) - exact) for seed in range(200)])
             for shots in (100, 10000)]
    assert error[0] / error[1] == pytest.approx(10, rel=0.15)


def test_wrong_shape_is_rejected():
    with pytest.raises(ValueError, match="expected shape"):
        linear_inversion(np.zeros((16, 9, 2)))


# ------------------------------------------------------------------------ physical chi


@pytest.mark.parametrize("n", [1, 2])
def test_projection_returns_a_physical_process(n):
    raw = linear_inversion(measure([ghz_circuit(n)], shots=50, seed=3))
    assert np.linalg.eigvalsh(raw).min() < -1e-3
    chi = project_cptp(raw)
    assert np.linalg.eigvalsh(chi).min() > -1e-9
    assert np.allclose(trace_condition(chi), np.eye(2**n), atol=1e-9)


def test_projection_leaves_a_physical_process_alone():
    chi = chi_from_kraus(random_channel(2, 4, seed=8))
    assert np.allclose(project_cptp(chi), chi, atol=1e-7)


def test_projection_gets_closer_to_the_truth():
    exact = chi_from_kraus([CNOT])
    raw = linear_inversion(measure([CNOT], shots=100, seed=1))
    assert np.linalg.norm(project_cptp(raw) - exact) < np.linalg.norm(raw - exact)


# ------------------------------------------------------------------------- reading chi


@pytest.mark.parametrize("gate", [H, H @ S, CNOT, zz_gate(0.7)])
def test_closest_unitary_recovers_a_noisy_gate(gate):
    p, d = 0.1, len(gate)
    found, noise = closest_unitary(chi_from_kraus(depolarizing(gate, p)))
    assert abs(np.trace(found.conj().T @ gate)) / d == pytest.approx(1)
    assert noise == pytest.approx(p * (1 - 1 / d**2))


def test_process_fidelity():
    assert process_fidelity(chi_from_kraus([H]), H) == pytest.approx(1)
    assert process_fidelity(chi_from_kraus(dephasing(np.eye(2), 0.2)), np.eye(2)) == pytest.approx(0.8)


def test_apply_process():
    kraus = amplitude_damping(X, 0.3)
    rho = np.array([[0.7, 0.2j], [-0.2j, 0.3]])
    direct = sum(k @ rho @ k.conj().T for k in kraus)
    assert np.allclose(apply_process(chi_from_kraus(kraus), rho), direct)


# ---------------------------------------------------------- same results as the 2023 code


@pytest.mark.parametrize("name, load", [
    ("one_qubit", lab_data.load_one_qubit), ("two_qubits", lab_data.load_two_qubits),
])
def test_same_process_matrix_as_the_original_scripts(name, load):
    """chi_2023_*.txt was produced by the 2023 scripts from the same (simulated) data
    files, without their intermediate rounding."""
    original = np.loadtxt(DATA / f"chi_2023_{name}.txt", dtype=complex)
    assert np.allclose(linear_inversion(load(DATA / f"{name}_simulated.txt")), original, atol=1e-9)


def test_files_survive_a_round_trip(tmp_path):
    one, two = probabilities([H]), probabilities([CNOT])
    lab_data.save_one_qubit(tmp_path / "1.txt", [one, one])
    lab_data.save_two_qubits(tmp_path / "2.txt", two)
    assert np.allclose(lab_data.load_one_qubit(tmp_path / "1.txt"), one, atol=1e-5)
    assert np.allclose(lab_data.load_two_qubits(tmp_path / "2.txt"), two, atol=1e-5)
