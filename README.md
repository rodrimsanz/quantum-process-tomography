# Quantum process tomography

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

What does a quantum gate really do, noise included? Prepare known states, apply the gate, measure, and solve for its **process matrix** χ. This repository does it for one qubit, two qubits, and any number *n*, with the reasons why *n* has to stay small. It includes **real data from a trapped-ion quantum computer**.

![One-qubit tomography in four steps: prepare four states, measure them in three bases, solve for the process matrix, and see how the gate deforms the Bloch sphere](figures/one_qubit.png)

*A Hadamard gate with amplitude damping, reconstructed from 1000 simulated shots per circuit. The gate turns the Bloch sphere; the damping shrinks it and pulls it towards |0⟩.*

## Real data

The data was measured in 2023 on the 5-qubit trapped-ion quantum computer of [Ferdinand Schmidt-Kaler's group](https://www.quantenbit.physik.uni-mainz.de/) at Johannes Gutenberg University Mainz. I analysed it in my bachelor thesis there, and it is published here with permission.

![Process matrix of the teleportation, the teleported states on the Bloch sphere, and the process matrix of the ZZ gate](figures/real_data.png)

- **Quantum teleportation** returns the input state almost untouched: fidelity 0.994 with the identity, or 0.98 once χ is made physical.
- **The two-qubit ZZ gate** flips both bits correctly in 98 to 99.6% of the shots, but almost no phase coherence is left. That explains why χ has four similar eigenvalues instead of one, a question that the thesis left open.

[Notebook 4](04_trapped_ion_data.ipynb) has the full analysis.

## Notebooks

| | |
|---|---|
| [1. One qubit](01_one_qubit.ipynb) | The method step by step, how to read χ, what each kind of noise does to the Bloch sphere |
| [2. Two qubits](02_two_qubits.ipynb) | An entangling ZZ gate: physical estimates, telling noise types apart, finding a wrong angle |
| [3. *n* qubits](03_n_qubits.ipynb) | A Toffoli gate, and how cost and error grow |
| [4. Trapped-ion data](04_trapped_ion_data.ipynb) | Teleportation and a ZZ gate, measured on real hardware |

Notebooks 1 to 3 use simulated data, so the right answer is known.

## How it works

Any process on *n* qubits can be written with the Pauli strings $P_a$ (II, IX, IY, ...):

```math
\mathcal{E}(\rho)=\sum_{ab}\chi_{ab}\,P_a\,\rho\,P_b^\dagger
```

Each measured probability is linear in χ, so the whole experiment is one linear system, $P=A\chi$:

```math
A_{(klo),(ab)}=\langle m_{lo}|P_a|\phi_k\rangle\,\langle m_{lo}|P_b|\phi_k\rangle^*
```

- $\phi_k$: input states, products of |0⟩, |1⟩, |+i⟩ and |+⟩
- $m_{lo}$: outcome *o* of measurement basis *l*, products of Z, X and Y

Inverting *A* gives χ. With finite data the result can be slightly unphysical, so `project_cptp` finds the closest matrix that is positive and trace preserving.

![Process matrix of an ideal ZZ gate next to the one reconstructed from noisy data](figures/two_qubits.png)

*Height is the modulus of each entry and colour is its phase. The four tall bars are the ZZ gate, (II − i ZZ)/√2. Noise lowers them and adds small ones.*

## The cost is exponential

Every extra qubit multiplies the number of circuits by 12: four input states times three bases.

| qubits | circuits, 12ⁿ | entries of χ, 16ⁿ | time at 1000 shots of 1 ms |
|---:|---:|---:|---:|
| 1 | 12 | 16 | 12 seconds |
| 2 | 144 | 256 | 2.4 minutes |
| 3 | 1,728 | 4,096 | 29 minutes |
| 4 | 20,736 | 65,536 | 5.8 hours |
| 5 | 248,832 | 1,048,576 | 2.9 days |
| 6 | 2,985,984 | 16,777,216 | 35 days |

![Number of circuits, probabilities and matrix entries, and measuring time, against the number of qubits](figures/scaling.png)

This is not a flaw of the code. An *n*-qubit process has 16ⁿ − 4ⁿ independent parameters, so learning all of them takes exponentially many measurements with any method.

The code does avoid one extra cost. States and measurements are products, so *A* is a product of one-qubit matrices and can be inverted one qubit at a time. For four qubits, that replaces a 350 GB matrix by a 24 × 16 one. It moves the limit, but does not remove it: χ itself still has 16ⁿ entries.

## Use it

```bash
pip install -r requirements.txt
```

```python
from simulate import CNOT, depolarizing, measure
from tomography import closest_unitary, linear_inversion, process_fidelity, project_cptp

data = measure(depolarizing(CNOT, 0.05), shots=1000)   # or your own data
chi = project_cptp(linear_inversion(data))

process_fidelity(chi, CNOT)
gate, noise_rate = closest_unitary(chi)
```

`data` has shape `(4**n, 3**n, 2**n)`: inputs in the order 0, 1, +i, +, bases in the order Z, X, Y, then outcomes. The number of qubits is read from the shape.

| file | |
|---|---|
| `tomography.py` | the method: linear system, inversion, physical estimate, fidelity, closest unitary |
| `simulate.py` | gates, noise models and finite statistics |
| `plots.py`, `make_figures.py` | the figures |
| `lab_data.py`, `data/` | the measured data and its loaders |
| `tests/` | `pip install -r requirements-dev.txt`, then `pytest` |

## Background

This started as the code of my bachelor thesis, *Quantum Process Tomography of Quantum State Teleportation on a Shuttling-based Trapped Ion Platform* (Rodrigo Martínez Sanz, Johannes Gutenberg University Mainz, 2023): two separate scripts, for one and two qubits. The method is the same, and the tests check that the results are too.

The raw file of the final teleportation run is lost. Its 12 mean probabilities are recovered from a matrix printed in the thesis. An earlier run, of 9 March 2023, is included as measured.

It assumes perfect state preparation and measurement, so their errors end up inside χ. Gate set tomography is the method that separates them.

- I. L. Chuang and M. A. Nielsen, [Prescription for experimental determination of the dynamics of a quantum black box](https://arxiv.org/abs/quant-ph/9610001), 1997
- M. Mohseni, A. T. Rezakhani and D. A. Lidar, [Quantum-process tomography: Resource analysis of different strategies](https://doi.org/10.1103/PhysRevA.77.032322), Phys. Rev. A 77, 032322 (2008)
