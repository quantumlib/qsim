# Copyright 2019 Google LLC. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

import cirq
import numpy as np
import pytest
import sympy

import qsimcirq
import qsimcirq.qsim_circuit


class NoiseTrigger(cirq.Gate):
    """A no-op gate with no _unitary_ method defined.

    Appending this gate to a circuit will force it to use qtrajectory, but the
    new circuit will otherwise behave identically to the original.
    """

    def _num_qubits_(self) -> int:
        return 1

    def _kraus_(self):
        return (np.asarray([1, 0, 0, 1]),)


def test_empty_circuit():
    result = qsimcirq.QSimSimulator().simulate(cirq.Circuit())
    assert result.final_state_vector.shape == (1,)


@pytest.mark.parametrize("mode", ["noiseless", "noisy"])
def test_empty_moment(mode: str):
    qs = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.X(qs[0]) ** 0.5,
        cirq.Moment(),
        cirq.X(qs[1]) ** 0.5,
    )

    if mode == "noisy":
        circuit.append(NoiseTrigger().on(qs[0]))

    result = qsimcirq.QSimSimulator().simulate(circuit)
    assert result.final_state_vector.shape == (4,)


def test_repeated_keys():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.Moment(cirq.measure(q0, key="m")),
        cirq.Moment(cirq.X(q1)),
        cirq.Moment(cirq.measure(q1, key="m")),
        cirq.Moment(cirq.X(q0)),
        cirq.Moment(cirq.measure(q0, key="m")),
        cirq.Moment(cirq.X(q1)),
        cirq.Moment(cirq.measure(q1, key="m")),
    )
    result = qsimcirq.QSimSimulator().run(circuit, repetitions=10)
    assert result.records["m"].shape == (10, 4, 1)
    assert np.all(result.records["m"][:, 0, :] == 0)
    assert np.all(result.records["m"][:, 1, :] == 1)
    assert np.all(result.records["m"][:, 2, :] == 1)
    assert np.all(result.records["m"][:, 3, :] == 0)


def test_repeated_keys_same_moment():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.Moment(cirq.X(q1)),
        cirq.Moment(cirq.measure(q0, key="m"), cirq.measure(q1, key="m")),
    )
    result = qsimcirq.QSimSimulator().run(circuit, repetitions=10)
    assert result.records["m"].shape == (10, 2, 1)
    assert np.all(result.records["m"][:, 0, :] == 0)
    assert np.all(result.records["m"][:, 1, :] == 1)


def test_repeated_keys_different_numbers_of_qubits():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.measure(q0, key="m"),
        cirq.measure(q0, q1, key="m"),
    )
    with pytest.raises(
        ValueError, match="repeated key 'm' with different numbers of qubits"
    ):
        _ = qsimcirq.QSimSimulator().run(circuit, repetitions=10)


def test_cirq_too_big_gate():
    # Pick qubits.
    a, b, c, d, e, f, g = [
        cirq.GridQubit(0, 0),
        cirq.GridQubit(0, 1),
        cirq.GridQubit(0, 2),
        cirq.GridQubit(1, 0),
        cirq.GridQubit(1, 1),
        cirq.GridQubit(1, 2),
        cirq.GridQubit(2, 0),
    ]

    class BigGate(cirq.Gate):
        def _num_qubits_(self):
            return 7

        def _qid_shape_(self):
            return (2,) * 7

        def _unitary_(self):
            return np.eye(128)

    # Create a circuit with a gate larger than 6 qubits.
    cirq_circuit = cirq.Circuit(BigGate().on(a, b, c, d, e, f, g))

    qsimSim = qsimcirq.QSimSimulator()
    with pytest.raises(NotImplementedError):
        qsimSim.compute_amplitudes(cirq_circuit, bitstrings=[0b0, 0b1])


def test_translate_matrix_gate_too_big():
    gate = cirq.MatrixGate(np.eye(128))
    with pytest.raises(
        NotImplementedError, match="only up to 6-qubit gates are supported"
    ):
        qsimcirq.qsim_circuit._translate_MatrixGate(gate)


def test_simulate_matrix_gate_too_big():
    qubits = cirq.LineQubit.range(7)
    gate = cirq.MatrixGate(np.eye(128))
    circuit = cirq.Circuit(gate.on(*qubits))

    qsim_sim = qsimcirq.QSimSimulator()
    with pytest.raises(
        NotImplementedError, match="only up to 6-qubit gates are supported"
    ):
        qsim_sim.compute_amplitudes(circuit, bitstrings=[0b0, 0b1])


def test_cirq_giant_identity():
    # Pick qubits.
    a, b, c, d, e, f, g, h = [
        cirq.GridQubit(0, 0),
        cirq.GridQubit(0, 1),
        cirq.GridQubit(0, 2),
        cirq.GridQubit(1, 0),
        cirq.GridQubit(1, 1),
        cirq.GridQubit(1, 2),
        cirq.GridQubit(2, 0),
        cirq.GridQubit(2, 1),
    ]

    # Create a circuit with a gate larger than 6 qubits.
    cirq_circuit = cirq.Circuit(
        cirq.IdentityGate(7).on(a, b, c, d, e, f, g),
        cirq.X(h),
    )

    no_id_circuit = cirq.Circuit(cirq.X(h))
    qsimSim = qsimcirq.QSimSimulator()

    assert qsimSim.simulate(cirq_circuit) == qsimSim.simulate(
        no_id_circuit, qubit_order=[a, b, c, d, e, f, g, h]
    )


def test_noise_alongside_multistep_decompose():
    class CustomZGate(cirq.Gate):
        """Implements Z as HXH."""

        def _num_qubits_(self):
            return 1

        def _decompose_(self, qubits):
            return [cirq.H(qubits[0]), cirq.X(qubits[0]), cirq.H(qubits[0])]

    # Simultaneous decomposing gate (CCNOT) and noise.
    qubits = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        CustomZGate().on(qubits[0]),
        cirq.bit_flip(p=0.5).on(qubits[1]),
        cirq.measure(*qubits, key="m"),
    )
    qsim_sim = qsimcirq.QSimSimulator()
    # Only need to verify that this succeeds, not precision of results.
    result = qsim_sim.run(circuit, repetitions=100)
    result_hist = result.histogram(key="m")
    assert result_hist[0] > 0
    assert result_hist[1] > 0


def test_translate_cirq_to_qtrajectory():
    q0, q1 = cirq.LineQubit.range(2)

    # General circuit with unitary, mixture, and channel.
    circuit = cirq.Circuit(
        cirq.H(q0),
        cirq.CNOT(q0, q1),
        cirq.bit_flip(0.1)(q0),
        cirq.depolarize(0.1)(q1),
    )
    qsim_circuit = qsimcirq.QSimCircuit(circuit)
    qsim_ncircuit, moment_indices = qsim_circuit.translate_cirq_to_qtrajectory()

    assert isinstance(qsim_ncircuit, qsimcirq.qsim.Circuit)
    assert qsim_ncircuit.num_qubits == 2
    # The circuit has 3 moments, and 4 gates are translated in total.
    assert moment_indices == [1, 2, 4]

    # Edge case: empty circuit.
    circuit_empty = cirq.Circuit()
    qsim_circuit_empty = qsimcirq.QSimCircuit(circuit_empty)
    qsim_ncircuit_empty, moment_indices_empty = (
        qsim_circuit_empty.translate_cirq_to_qtrajectory()
    )

    assert isinstance(qsim_ncircuit_empty, qsimcirq.qsim.Circuit)
    assert qsim_ncircuit_empty.num_qubits == 0
    assert moment_indices_empty == []

    # Edge case: circuit with only unitary gates.
    circuit_unitary = cirq.Circuit(cirq.X(q0), cirq.H(q1))
    qsim_circuit_unitary = qsimcirq.QSimCircuit(circuit_unitary)
    qsim_ncircuit_unitary, moment_indices_unitary = (
        qsim_circuit_unitary.translate_cirq_to_qtrajectory()
    )

    assert isinstance(qsim_ncircuit_unitary, qsimcirq.qsim.Circuit)
    assert qsim_ncircuit_unitary.num_qubits == 2
    assert moment_indices_unitary == [2]

    # Edge case: unparseable operation.
    class UnparseableOp(cirq.Operation):
        @property
        def qubits(self):
            return (q0,)

        def with_qubits(self, *new_qubits):
            return self

    circuit_unparseable = cirq.Circuit(UnparseableOp())
    qsim_circuit_unparseable = qsimcirq.QSimCircuit(circuit_unparseable)
    with pytest.raises(ValueError, match="Encountered unparseable op"):
        qsim_circuit_unparseable.translate_cirq_to_qtrajectory()


@pytest.mark.parametrize("mode", ["noiseless", "noisy"])
def test_cirq_qsim_simulate(mode: str):
    # Pick qubits.
    a, b, c, d = [
        cirq.GridQubit(0, 0),
        cirq.GridQubit(0, 1),
        cirq.GridQubit(1, 1),
        cirq.GridQubit(1, 0),
    ]

    # Create a circuit
    cirq_circuit = cirq.Circuit(
        cirq.X(a) ** 0.5,  # Square root of X.
        cirq.Y(b) ** 0.5,  # Square root of Y.
        cirq.Z(c),  # Z.
        cirq.CZ(a, d),  # ControlZ.
    )

    if mode == "noisy":
        cirq_circuit.append(NoiseTrigger().on(a))

    qsimSim = qsimcirq.QSimSimulator()
    result = qsimSim.compute_amplitudes(cirq_circuit, bitstrings=[0b0100, 0b1011])
    assert np.allclose(result, [0.5j, 0j])


@pytest.mark.parametrize("mode", ["noiseless", "noisy"])
def test_cirq_qsim_simulate_fullstate(mode: str):
    # Pick qubits.
    a, b, c, d = [
        cirq.GridQubit(0, 0),
        cirq.GridQubit(0, 1),
        cirq.GridQubit(1, 1),
        cirq.GridQubit(1, 0),
    ]

    # Create a circuit.
    cirq_circuit = cirq.Circuit(
        cirq.Moment(
            cirq.X(a) ** 0.5,  # Square root of X.
            cirq.H(b),  # Hadamard.
            cirq.X(c),  # X.
            cirq.H(d),  # Hadamard.
        ),
        cirq.Moment(
            cirq.X(a) ** 0.5,  # Square root of X.
            cirq.CX(b, c),  # ControlX.
            cirq.S(d),  # S (square root of Z).
        ),
        cirq.Moment(
            cirq.I(a),
            cirq.ISWAP(b, c),
        ),
    )

    if mode == "noisy":
        cirq_circuit.append(NoiseTrigger().on(a))

    qsimSim = qsimcirq.QSimSimulator()
    result = qsimSim.simulate(cirq_circuit, qubit_order=[a, b, c, d])
    assert result.state_vector().shape == (16,)
    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate(cirq_circuit, qubit_order=[a, b, c, d])
    # When using rotation gates such as S, qsim may add a global phase relative
    # to other simulators. This is fine, as the result is equivalent.
    assert cirq.linalg.allclose_up_to_global_phase(
        result.state_vector(), cirq_result.state_vector()
    )


@pytest.mark.parametrize("mode", ["noiseless", "noisy"])
def test_cirq_qsim_simulate_sweep(mode: str):
    # Pick qubits.
    a, b = [
        cirq.GridQubit(0, 0),
        cirq.GridQubit(0, 1),
    ]
    x = sympy.Symbol("x")

    # Create a circuit.
    cirq_circuit = cirq.Circuit(
        cirq.Moment(
            cirq.X(a) ** x,
            cirq.H(b),  # Hadamard.
        ),
        cirq.Moment(
            cirq.CX(a, b),  # ControlX.
        ),
    )

    if mode == "noisy":
        cirq_circuit.append(NoiseTrigger().on(a))

    params = [{x: 0.25}, {x: 0.5}, {x: 0.75}]
    qsimSim = qsimcirq.QSimSimulator()
    qsim_result = qsimSim.simulate_sweep(cirq_circuit, params)
    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate_sweep(cirq_circuit, params)

    for i in range(len(qsim_result)):
        assert cirq.linalg.allclose_up_to_global_phase(
            qsim_result[i].state_vector(), cirq_result[i].state_vector()
        )

    # initial_state supports bitstrings.
    qsim_result = qsimSim.simulate_sweep(cirq_circuit, params, initial_state=0b01)
    cirq_result = cirqSim.simulate_sweep(cirq_circuit, params, initial_state=0b01)
    for i in range(len(qsim_result)):
        assert cirq.linalg.allclose_up_to_global_phase(
            qsim_result[i].state_vector(), cirq_result[i].state_vector()
        )

    # initial_state supports state vectors.
    initial_state = np.asarray([0.5j, 0.5, -0.5j, -0.5], dtype=np.complex64)
    qsim_result = qsimSim.simulate_sweep(
        cirq_circuit, params, initial_state=initial_state
    )
    cirq_result = cirqSim.simulate_sweep(
        cirq_circuit, params, initial_state=initial_state
    )
    for i in range(len(qsim_result)):
        assert cirq.linalg.allclose_up_to_global_phase(
            qsim_result[i].state_vector(), cirq_result[i].state_vector()
        )


def test_input_vector_validation():
    cirq_circuit = cirq.Circuit(cirq.X(cirq.LineQubit(0)), cirq.X(cirq.LineQubit(1)))
    params = [{}]
    qsimSim = qsimcirq.QSimSimulator()

    with pytest.raises(ValueError):
        initial_state = np.asarray([0.25] * 16, dtype=np.complex64)
        qsimSim.simulate_sweep(cirq_circuit, params, initial_state=initial_state)

    with pytest.raises(TypeError):
        initial_state = np.asarray([0.5] * 4)
        qsimSim.simulate_sweep(cirq_circuit, params, initial_state=initial_state)


def test_numpy_params():
    q0 = cirq.LineQubit(0)
    x, y = sympy.Symbol("x"), sympy.Symbol("y")
    circuit = cirq.Circuit(cirq.X(q0) ** x, cirq.H(q0) ** y)
    prs = [{x: np.int64(0), y: np.int64(1)}, {x: np.int64(1), y: np.int64(0)}]

    qsim_simulator = qsimcirq.QSimSimulator()
    qsim_result = qsim_simulator.simulate_sweep(circuit, params=prs)
    assert qsim_result is not None


def test_confusion_matrix_exception():
    qubit = cirq.LineQubit(0)
    cmap = {(0,): np.array([[0.8, 0.2], [0.2, 0.8]])}
    circuit = cirq.Circuit()
    circuit += cirq.X(qubit)
    circuit += cirq.MeasurementGate(1, confusion_map=cmap)(qubit)
    x, y = sympy.Symbol("x"), sympy.Symbol("y")
    prs = [{x: np.int64(0), y: np.int64(1)}]
    qsim_simulator = qsimcirq.QSimSimulator()
    with pytest.raises(
        ValueError, match="Confusion Matrices are not currently supported"
    ):
        _ = qsim_simulator.simulate_sweep(circuit, params=prs)


def test_invalid_params():
    # Parameters must have numeric values.
    q0 = cirq.LineQubit(0)
    x, y = sympy.Symbol("x"), sympy.Symbol("y")
    circuit = cirq.Circuit(cirq.X(q0) ** x, cirq.H(q0) ** y)
    prs = [{x: np.int64(0), y: np.int64(1)}, {x: np.int64(1), y: "z"}]
    sweep = cirq.ListSweep(prs)

    qsim_simulator = qsimcirq.QSimSimulator()
    with pytest.raises(ValueError, match="Parameters must be numeric"):
        _ = qsim_simulator.simulate_sweep(circuit, params=sweep)


def test_iterable_qubit_order():
    # Check to confirm that iterable qubit_order works in all cases.
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.H(q0),
        cirq.H(q1),
    )
    qsim_simulator = qsimcirq.QSimSimulator()

    assert qsim_simulator.compute_amplitudes(
        circuit,
        bitstrings=[0b00, 0b01],
        qubit_order=reversed([q1, q0]),
    ) == qsim_simulator.compute_amplitudes(circuit, bitstrings=[0b00, 0b01])

    assert qsim_simulator.simulate(
        circuit, qubit_order=reversed([q1, q0])
    ) == qsim_simulator.simulate(circuit)

    assert qsim_simulator.simulate_expectation_values_sweep(
        circuit,
        observables=[cirq.X(q0) * cirq.Z(q1)],
        params={},
        qubit_order=reversed([q1, q0]),
        permit_terminal_measurements=True,
    ) == qsim_simulator.simulate_expectation_values_sweep(
        circuit,
        observables=[cirq.X(q0) * cirq.Z(q1)],
        params={},
        permit_terminal_measurements=True,
    )


@pytest.mark.parametrize("mode", ["noiseless", "noisy"])
def test_preserve_qubits(mode: str):
    # Check to confirm that qubits in qubit_order appear in the result.
    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.X(q[0]))
    if mode == "noisy":
        circuit.append(NoiseTrigger().on(q[0]))
    circuit_with_id = circuit + cirq.I(q[1])
    qsim_simulator = qsimcirq.QSimSimulator()
    order_result = qsim_simulator.simulate(circuit, qubit_order=q)
    id_result = qsim_simulator.simulate(circuit_with_id)

    assert order_result == id_result
    assert order_result.final_state_vector.shape == (4,)


@pytest.mark.parametrize("mode", ["noiseless", "noisy"])
def test_cirq_qsim_run(mode: str):
    # Pick qubits.
    a, b, c, d = [
        cirq.GridQubit(0, 0),
        cirq.GridQubit(0, 1),
        cirq.GridQubit(1, 1),
        cirq.GridQubit(1, 0),
    ]
    # Create a circuit
    cirq_circuit = cirq.Circuit(
        cirq.X(a) ** 0.5,  # Square root of X.
        cirq.Y(b) ** 0.5,  # Square root of Y.
        cirq.Z(c),  # Z.
        cirq.CZ(a, d),  # ControlZ.
        # measure qubits
        cirq.measure(a, key="ma"),
        cirq.measure(b, key="mb"),
        cirq.measure(c, key="mc"),
        cirq.measure(d, key="md"),
    )
    if mode == "noisy":
        cirq_circuit.append(NoiseTrigger().on(a))

    qsimSim = qsimcirq.QSimSimulator()
    assert isinstance(qsimSim, cirq.SimulatesSamples)

    result = qsimSim.run(cirq_circuit, repetitions=5)
    for _, value in result.measurements.items():
        assert value.shape == (5, 1)


def test_qsim_invert_mask():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.measure(q0, q1, key="d", invert_mask=[False, True]),
    )
    cirq_sample = cirq.Simulator().sample(circuit, repetitions=5)
    qsim_sample = qsimcirq.QSimSimulator().sample(circuit, repetitions=5)
    assert qsim_sample.equals(cirq_sample)


def test_qsim_invert_mask_different_qubits():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.measure(q1, key="a", invert_mask=[True]),
        cirq.measure(q0, key="b", invert_mask=[True]),
        cirq.measure(q0, q1, key="c", invert_mask=[False, True]),
        cirq.measure(q1, q0, key="d", invert_mask=[False, True]),
    )
    cirq_sample = cirq.Simulator().sample(circuit, repetitions=5)
    qsim_sample = qsimcirq.QSimSimulator().sample(circuit, repetitions=5)
    assert qsim_sample.equals(cirq_sample)


def test_qsim_invert_mask_intermediate_measure():
    q0, q1 = cirq.LineQubit.range(2)
    # The dataframe generated by this should be all zeroes.
    circuit = cirq.Circuit(
        cirq.measure(q0, q1, key="a", invert_mask=[False, False]),
        cirq.X(q0),
        cirq.measure(q0, q1, key="b", invert_mask=[True, False]),
        cirq.X(q1),
        cirq.measure(q0, q1, key="c", invert_mask=[True, True]),
        cirq.X(q0),
        cirq.measure(q0, q1, key="d", invert_mask=[False, True]),
    )
    cirq_sample = cirq.Simulator().sample(circuit, repetitions=5)
    qsim_sample = qsimcirq.QSimSimulator().sample(circuit, repetitions=5)
    assert qsim_sample.equals(cirq_sample)


@pytest.mark.parametrize("mode", ["noiseless", "noisy"])
def test_qsim_run_vs_cirq_run(mode: str):
    # Simple circuit, want to check mapping of qubit(s) to their measurements
    a, b, c, d = [
        cirq.GridQubit(0, 0),
        cirq.GridQubit(0, 1),
        cirq.GridQubit(1, 0),
        cirq.GridQubit(1, 1),
    ]
    circuit = cirq.Circuit(
        cirq.X(b),
        cirq.CX(b, d),
        cirq.measure(a, b, c, key="mabc"),
        cirq.measure(d, key="md"),
    )

    if mode == "noisy":
        circuit.append(NoiseTrigger().on(a))

    # run in cirq
    simulator = cirq.Simulator()
    cirq_result = simulator.run(circuit, repetitions=20)

    # run in qsim
    qsim_simulator = qsimcirq.QSimSimulator()
    qsim_result = qsim_simulator.run(circuit, repetitions=20)

    # are they the same?
    assert qsim_result == cirq_result


@pytest.mark.parametrize("mode", ["noiseless", "noisy"])
def test_expectation_values(mode: str):
    a, b = [
        cirq.GridQubit(0, 0),
        cirq.GridQubit(0, 1),
    ]
    x_exp = sympy.Symbol("x_exp")
    h_exp = sympy.Symbol("h_exp")
    circuit = cirq.Circuit(
        cirq.X(a) ** x_exp,
        cirq.H(b),
        cirq.H(a) ** h_exp,
        cirq.H(b) ** h_exp,
    )
    params = [
        {x_exp: 0, h_exp: 0},  # |0+)
        {x_exp: 1, h_exp: 0},  # |1+)
        {x_exp: 0, h_exp: 1},  # |+0)
        {x_exp: 1, h_exp: 1},  # |-0)
    ]
    psum1 = cirq.Z(a) + 3 * cirq.X(b)
    psum2 = cirq.X(a) - 3 * cirq.Z(b)
    psum3 = cirq.I(a) * 3

    if mode == "noisy":
        circuit.append(NoiseTrigger().on(a))

    qsim_simulator = qsimcirq.QSimSimulator()
    qsim_result = qsim_simulator.simulate_expectation_values_sweep(
        circuit, [psum1, psum2, psum3], params
    )

    cirq_simulator = cirq.Simulator()
    cirq_result = cirq_simulator.simulate_expectation_values_sweep(
        circuit, [psum1, psum2, psum3], params
    )

    assert cirq.approx_eq(qsim_result, cirq_result, atol=1e-5)


@pytest.mark.parametrize("mode", ["noiseless", "noisy"])
def test_moment_expectation_values(mode: str):
    # Perform a single-pass Rabi oscillation, measuring Z at each step.
    q0 = cirq.LineQubit(0)
    steps = 20
    circuit = cirq.Circuit(*[cirq.X(q0) ** 0.05 for _ in range(steps)])
    psum = cirq.Z(q0)
    params = {}

    if mode == "noisy":
        circuit.append(NoiseTrigger().on(q0))

    qsim_simulator = qsimcirq.QSimSimulator()
    qsim_result = qsim_simulator.simulate_moment_expectation_values(
        circuit, psum, params
    )
    # Omit noise trigger element
    results = [r[0] for r in qsim_result][:steps]
    assert np.allclose(
        [result.real for result in results],
        [np.cos(np.pi * (i + 1) / 20) for i in range(steps)],
        atol=1e-6,
    )


@pytest.mark.parametrize("mode", ["noiseless", "noisy"])
def test_select_moment_expectation_values(mode: str):
    # Measure different observables after specified steps.
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.Moment(cirq.X(q0), cirq.H(q1)),
        cirq.Moment(cirq.H(q0), cirq.Z(q1)),
        cirq.Moment(cirq.Z(q0), cirq.H(q1)),
        cirq.Moment(cirq.H(q0), cirq.X(q1)),
    )
    psum_map = {
        0: cirq.Z(q0),
        1: [cirq.X(q0), cirq.Z(q1)],
        3: [cirq.Z(q0), cirq.Z(q1)],
    }
    params = {}

    if mode == "noisy":
        circuit.append(NoiseTrigger().on(q0))

    qsim_simulator = qsimcirq.QSimSimulator()
    qsim_result = qsim_simulator.simulate_moment_expectation_values(
        circuit, psum_map, params
    )
    expected_results = [[-1], [-1, 0], [1, 1]]
    for i, result in enumerate(qsim_result):
        assert np.allclose(result, expected_results[i])


def test_expectation_values_terminal_measurement_check():
    a, b = [
        cirq.GridQubit(0, 0),
        cirq.GridQubit(0, 1),
    ]
    circuit = cirq.Circuit(cirq.X(a), cirq.H(b), cirq.measure(a, b, key="m"))
    psum = cirq.Z(a) + 3 * cirq.X(b)

    qsim_simulator = qsimcirq.QSimSimulator()
    with pytest.raises(ValueError, match="Provided circuit has terminal measurements"):
        _ = qsim_simulator.simulate_expectation_values(circuit, [psum])

    # permit_terminal_measurements disables the error.
    qsim_simulator.simulate_expectation_values(
        circuit, [psum], permit_terminal_measurements=True
    )


@pytest.mark.parametrize("mode", ["noiseless", "noisy"])
def test_intermediate_measure(mode: str):
    # Demonstrate that intermediate measurement is possible.
    a, b = [
        cirq.GridQubit(0, 0),
        cirq.GridQubit(0, 1),
    ]
    circuit = cirq.Circuit(
        cirq.X(a),
        cirq.CX(a, b),
        cirq.measure(a, b, key="m1"),
        cirq.CZ(a, b),
        cirq.measure(a, b, key="m2"),
        cirq.X(a),
        cirq.CX(a, b),
        cirq.measure(a, b, key="m3"),
        # Trailing gates with no measurement do not affect results.
        cirq.H(a),
        cirq.H(b),
    )

    if mode == "noisy":
        circuit.append(NoiseTrigger().on(a))

    simulator = cirq.Simulator()
    cirq_result = simulator.run(circuit, repetitions=20)

    qsim_simulator = qsimcirq.QSimSimulator()
    qsim_result = qsim_simulator.run(circuit, repetitions=20)

    assert qsim_result == cirq_result


@pytest.mark.parametrize("mode", ["noiseless", "noisy"])
def test_sampling_nondeterminism(mode: str):
    # Ensure that reusing a QSimSimulator doesn't reuse the original seed.
    q = cirq.GridQubit(0, 0)
    circuit = cirq.Circuit(cirq.H(q), cirq.measure(q, key="m"))
    if mode == "noisy":
        circuit.append(NoiseTrigger().on(q))

    qsim_simulator = qsimcirq.QSimSimulator()
    qsim_result = qsim_simulator.run(circuit, repetitions=100)

    result_counts = qsim_result.histogram(key="m")
    assert result_counts[0] > 1
    assert result_counts[1] > 1


def test_matrix1_gate():
    q = cirq.LineQubit(0)
    m = np.array([[1, 1j], [1j, 1]]) * np.sqrt(0.5)

    cirq_circuit = cirq.Circuit(cirq.MatrixGate(m).on(q))
    qsimSim = qsimcirq.QSimSimulator()
    result = qsimSim.simulate(cirq_circuit)
    assert result.state_vector().shape == (2,)
    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate(cirq_circuit)
    assert cirq.linalg.allclose_up_to_global_phase(
        result.state_vector(), cirq_result.state_vector()
    )


def test_matrix2_gate():
    qubits = cirq.LineQubit.range(2)
    m = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])

    cirq_circuit = cirq.Circuit(cirq.MatrixGate(m).on(*qubits))
    qsimSim = qsimcirq.QSimSimulator()
    result = qsimSim.simulate(cirq_circuit, qubit_order=qubits)
    assert result.state_vector().shape == (4,)
    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate(cirq_circuit, qubit_order=qubits)
    assert cirq.linalg.allclose_up_to_global_phase(
        result.state_vector(), cirq_result.state_vector()
    )


def test_big_matrix_gates():
    qubits = cirq.LineQubit.range(3)
    # Toffoli gate as a matrix.
    m = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0, 1, 0],
        ]
    )

    cirq_circuit = cirq.Circuit(
        cirq.H(qubits[0]),
        cirq.H(qubits[1]),
        cirq.MatrixGate(m).on(*qubits),
    )
    qsimSim = qsimcirq.QSimSimulator()
    result = qsimSim.simulate(cirq_circuit, qubit_order=qubits)
    assert result.state_vector().shape == (8,)
    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate(cirq_circuit, qubit_order=qubits)
    assert cirq.linalg.allclose_up_to_global_phase(
        result.state_vector(), cirq_result.state_vector()
    )


def test_decompose_to_matrix_gates():
    class UnknownThreeQubitGate(cirq.ops.Gate):
        """This gate is not recognized by qsim, and cannot be decomposed.

        qsim should attempt to convert it to a MatrixGate to resolve the issue.
        """

        def __init__(self):
            pass

        def _num_qubits_(self):
            return 3

        def _qid_shape_(self):
            return (2, 2, 2)

        def _unitary_(self):
            # Toffoli gate as a matrix.
            return np.array(
                [
                    [1, 0, 0, 0, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0, 0, 0],
                    [0, 0, 1, 0, 0, 0, 0, 0],
                    [0, 0, 0, 1, 0, 0, 0, 0],
                    [0, 0, 0, 0, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 1],
                    [0, 0, 0, 0, 0, 0, 1, 0],
                ]
            )

    qubits = cirq.LineQubit.range(3)
    cirq_circuit = cirq.Circuit(
        cirq.H(qubits[0]),
        cirq.H(qubits[1]),
        UnknownThreeQubitGate().on(*qubits),
    )
    qsimSim = qsimcirq.QSimSimulator()
    result = qsimSim.simulate(cirq_circuit, qubit_order=qubits)
    assert result.state_vector().shape == (8,)
    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate(cirq_circuit, qubit_order=qubits)
    assert cirq.linalg.allclose_up_to_global_phase(
        result.state_vector(), cirq_result.state_vector()
    )


def test_add_op_to_opstring_controlled_gate_error():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CX(q1, q0)
    opstring = qsimcirq.qsim.OpString()
    qubit_to_index_dict = {q0: 0, q1: 1}
    with pytest.raises(
        ValueError, match="OpString should only have Paulis; got GateKind.kCX"
    ):
        qsimcirq.add_op_to_opstring(op, qubit_to_index_dict, opstring)


def test_basic_controlled_gate():
    qubits = cirq.LineQubit.range(3)

    cirq_circuit = cirq.Circuit(
        cirq.H(qubits[1]),
        cirq.Y(qubits[2]),
        cirq.X(qubits[0]).controlled_by(qubits[1]),
        cirq.CX(*qubits[1:]).controlled_by(qubits[0]),
        cirq.H(qubits[1]).controlled_by(qubits[0], qubits[2]),
    )
    qsimSim = qsimcirq.QSimSimulator()
    result = qsimSim.simulate(cirq_circuit, qubit_order=qubits)
    assert result.state_vector().shape == (8,)
    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate(cirq_circuit, qubit_order=qubits)
    assert cirq.linalg.allclose_up_to_global_phase(
        result.state_vector(), cirq_result.state_vector()
    )


def test_controlled_matrix_gates():
    qubits = cirq.LineQubit.range(4)
    m1 = np.array([[1, 1j], [1j, 1]]) * np.sqrt(0.5)
    m2 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])

    cirq_circuit = cirq.Circuit(
        cirq.MatrixGate(m1).on(qubits[0]).controlled_by(qubits[3]),
        cirq.MatrixGate(m2).on(*qubits[1:3]).controlled_by(qubits[0]),
        cirq.MatrixGate(m1)
        .on(qubits[2])
        .controlled_by(qubits[0], qubits[1], qubits[3]),
        cirq.MatrixGate(m2).on(qubits[0], qubits[3]).controlled_by(*qubits[1:3]),
    )
    qsimSim = qsimcirq.QSimSimulator()
    result = qsimSim.simulate(cirq_circuit, qubit_order=qubits)
    assert result.state_vector().shape == (16,)
    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate(cirq_circuit, qubit_order=qubits)
    assert cirq.linalg.allclose_up_to_global_phase(
        result.state_vector(), cirq_result.state_vector()
    )


def test_control_values():
    qubits = cirq.LineQubit.range(3)

    cirq_circuit = cirq.Circuit(
        # Controlled by |01) state on qubits 1 and 2
        cirq.X(qubits[0]).controlled_by(*qubits[1:], control_values=[0, 1]),
        # Controlled by either |0) or |1) on qubit 0 (i.e., uncontrolled)
        cirq.X(qubits[1]).controlled_by(qubits[0], control_values=[(0, 1)]),
        # Controlled by |10) state on qubits 0 and 1
        cirq.X(qubits[2]).controlled_by(qubits[1], qubits[0], control_values=[0, 1]),
    )
    qsimSim = qsimcirq.QSimSimulator()
    result = qsimSim.simulate(cirq_circuit, qubit_order=qubits)
    assert result.state_vector().shape == (8,)
    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate(cirq_circuit, qubit_order=qubits)
    assert cirq.linalg.allclose_up_to_global_phase(
        result.state_vector(), cirq_result.state_vector()
    )

    qubits = cirq.LineQid.for_qid_shape([2, 3, 2])
    cirq_circuit = cirq.Circuit(
        # Controlled by |12) state on qubits 0 and 1
        # Since qsim does not support qudits (yet), this gate is omitted.
        cirq.X(qubits[2]).controlled_by(*qubits[:2], control_values=[1, 2]),
    )
    qsimSim = qsimcirq.QSimSimulator()
    with pytest.raises(
        ValueError, match="Cannot translate control values other than 0 and 1"
    ):
        _ = qsimSim.simulate(cirq_circuit, qubit_order=qubits)


def test_control_limits():
    # qsim allows any number of controls, but at most 4 target qubits.
    # Uncontrolled gates may have up to 6 qubits.
    qubits = cirq.LineQubit.range(6)
    CCCCCH = cirq.H(qubits[0]).controlled_by(*qubits[1:])
    HHHHH = cirq.MatrixGate(cirq.unitary(cirq.Circuit(cirq.H.on_each(*qubits[1:])))).on(
        *qubits[1:]
    )
    CHHHHH = HHHHH.controlled_by(qubits[0])

    qsimSim = qsimcirq.QSimSimulator()
    result = qsimSim.simulate(cirq.Circuit(CCCCCH), qubit_order=qubits)
    assert result.state_vector().shape == (64,)

    result = qsimSim.simulate(cirq.Circuit(HHHHH), qubit_order=qubits)
    assert result.state_vector().shape == (64,)

    with pytest.raises(
        NotImplementedError, match="Received control gate on 5 target qubits"
    ):
        _ = qsimSim.simulate(cirq.Circuit(CHHHHH), qubit_order=qubits)


def test_decomposable_gate():
    qubits = cirq.LineQubit.range(4)

    # The Toffoli gate (CCX) decomposes into multiple qsim-supported gates.
    cirq_circuit = cirq.Circuit(
        cirq.H(qubits[0]),
        cirq.H(qubits[1]),
        cirq.Moment(
            cirq.CCX(*qubits[:3]),
            cirq.H(qubits[3]),
        ),
        cirq.H(qubits[2]),
        cirq.H(qubits[3]),
    )

    qsimSim = qsimcirq.QSimSimulator()
    result = qsimSim.simulate(cirq_circuit, qubit_order=qubits)
    assert result.state_vector().shape == (16,)
    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate(cirq_circuit, qubit_order=qubits)
    # Decomposition may result in gates which add a global phase.
    assert cirq.linalg.allclose_up_to_global_phase(
        result.state_vector(), cirq_result.state_vector()
    )


def test_complicated_decomposition():
    qubits = cirq.LineQubit.range(4)

    # The QFT gate decomposes cleanly into the qsim gateset.
    cirq_circuit = cirq.Circuit(cirq.QuantumFourierTransformGate(4).on(*qubits))

    qsimSim = qsimcirq.QSimSimulator()
    result = qsimSim.simulate(cirq_circuit, qubit_order=qubits)
    assert result.state_vector().shape == (16,)
    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate(cirq_circuit, qubit_order=qubits)
    # Decomposition may result in gates which add a global phase.
    assert cirq.linalg.allclose_up_to_global_phase(
        result.state_vector(), cirq_result.state_vector()
    )


# Helper class for noisy circuit tests.
class NoiseStep(cirq.Gate):
    def __init__(self, matrix, num_qubits=1):
        self._matrix = matrix
        self._num_qubits = num_qubits

    def _num_qubits_(self):
        return self._num_qubits

    def _unitary_(self):
        # Not necessarily a unitary.
        return self._matrix

    def __str__(self):
        return f"NoiseStep({self._matrix})"

    def __repr__(self):
        return str(self)


@pytest.mark.filterwarnings("ignore:.*skipping renormalization.*")
def test_mixture_simulation():
    q0, q1 = cirq.LineQubit.range(2)
    pflip = cirq.phase_flip(p=0.4)
    bflip = cirq.bit_flip(p=0.6)
    cirq_circuit = cirq.Circuit(
        cirq.X(q0) ** 0.5,
        cirq.X(q1) ** 0.5,
        pflip.on(q0),
        bflip.on(q1),
    )

    possible_circuits = [
        cirq.Circuit(cirq.X(q0) ** 0.5, cirq.X(q1) ** 0.5, pf, bf)
        # Extract the operators from the mixtures to construct trajectories.
        for pf in [NoiseStep(m).on(q0) for m in cirq.kraus(pflip)]
        for bf in [NoiseStep(m).on(q1) for m in cirq.kraus(bflip)]
    ]
    possible_states = [
        cirq.Simulator().simulate(pc).state_vector() for pc in possible_circuits
    ]
    # Since some "gates" were non-unitary, we must normalize.
    possible_states = [ps / np.linalg.norm(ps) for ps in possible_states]

    # Minimize flaky tests with a fixed seed.
    qsimSim = qsimcirq.QSimSimulator(seed=1)
    result_hist = [0] * len(possible_states)
    run_count = 100
    for _ in range(run_count):
        result = qsimSim.simulate(cirq_circuit, qubit_order=[q0, q1])
        for i, ps in enumerate(possible_states):
            if cirq.allclose_up_to_global_phase(result.state_vector(), ps):
                result_hist[i] += 1
                break

    # Each observed result should match one of the possible_results.
    assert sum(result_hist) == run_count
    # Over 100 runs, it's reasonable to expect all four outcomes.
    assert all(result_count > 0 for result_count in result_hist)


@pytest.mark.filterwarnings("ignore:.*skipping renormalization.*")
def test_channel_simulation():
    q0, q1 = cirq.LineQubit.range(2)
    # These probabilities are set unreasonably high in order to reduce the number
    # of runs required to observe every possible operator.
    amp_damp = cirq.amplitude_damp(gamma=0.5)
    gen_amp_damp = cirq.generalized_amplitude_damp(p=0.4, gamma=0.6)
    cirq_circuit = cirq.Circuit(
        cirq.X(q0) ** 0.5,
        cirq.X(q1) ** 0.5,
        amp_damp.on(q0),
        gen_amp_damp.on(q1),
    )

    possible_circuits = [
        cirq.Circuit(cirq.X(q0) ** 0.5, cirq.X(q1) ** 0.5, ad, gad)
        # Extract the operators from the channels to construct trajectories.
        for ad in [NoiseStep(m).on(q0) for m in cirq.kraus(amp_damp)]
        for gad in [NoiseStep(m).on(q1) for m in cirq.kraus(gen_amp_damp)]
    ]
    possible_states = [
        cirq.Simulator().simulate(pc).state_vector() for pc in possible_circuits
    ]
    # Since some "gates" were non-unitary, we must normalize.
    possible_states = [ps / np.linalg.norm(ps) for ps in possible_states]

    # Minimize flaky tests with a fixed seed.
    qsimSim = qsimcirq.QSimSimulator(seed=1)
    result_hist = [0] * len(possible_states)
    run_count = 200
    for _ in range(run_count):
        result = qsimSim.simulate(cirq_circuit, qubit_order=[q0, q1])
        for i, ps in enumerate(possible_states):
            if cirq.allclose_up_to_global_phase(result.state_vector(), ps):
                result_hist[i] += 1
                break

    # Each observed result should match one of the possible_results.
    assert sum(result_hist) == run_count
    # Over 200 runs, it's reasonable to expect all eight outcomes.
    assert all(result_count > 0 for result_count in result_hist)


# Helper class for multi-qubit noisy circuit tests.
class NoiseChannel(cirq.Gate):
    def __init__(self, *prob_mat_pairs, num_qubits=1):
        self._prob_op_pairs = [
            (prob, NoiseStep(m, num_qubits)) for prob, m in prob_mat_pairs
        ]
        self._num_qubits = num_qubits

    def _num_qubits_(self):
        return self._num_qubits

    def _kraus_(self):
        return [cirq.unitary(op) for _, op, in self._prob_op_pairs]

    def steps(self):
        return [m for _, m in self._prob_op_pairs]

    def __str__(self):
        return f"NoiseChannel({self._prob_op_pairs})"

    def __repr__(self):
        return str(self)


# Helper class for multi-qubit noisy circuit tests.
class NoiseMixture(NoiseChannel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _mixture_(self):
        # Cirq's mixture() function in mixture_protocol.py returns tuples of
        # the form (probability, unitary operation). It does this by applying
        # Cirq's unitary() function to the second elements of the tuples
        # returned from here. Now, the values in self._prob_op_pairs will be
        # tuples of the form (probability, NoiseStep). NoiseStep defines a
        # _unitary_() method that simply returns the array as-is. Thus, when
        # Cirq's mixture() function gets the value returned here and calls
        # unitary() on those NoiseStep objects, the values unitary() returns
        # will not actually be unitary. This is done knowingly. The nonunitary
        # values are eventually normalized in test_multi_qubit_noise().
        return [(prob, op) for prob, op, in self._prob_op_pairs]


@pytest.mark.parametrize(
    "cx_qubits",
    [
        [cirq.LineQubit(0), cirq.LineQubit(1)],
        [cirq.LineQubit(0), cirq.LineQubit(2)],
        [cirq.LineQubit(1), cirq.LineQubit(0)],
        [cirq.LineQubit(1), cirq.LineQubit(2)],
        [cirq.LineQubit(2), cirq.LineQubit(0)],
        [cirq.LineQubit(2), cirq.LineQubit(1)],
    ],
)
@pytest.mark.parametrize("noise_type", [NoiseMixture, NoiseChannel])
@pytest.mark.filterwarnings("ignore:.*skipping renormalization.*")
def test_multi_qubit_noise(cx_qubits, noise_type):
    # Tests that noise across multiple qubits works correctly.
    qs = cirq.LineQubit.range(3)
    for q in qs:
        if q not in cx_qubits:
            q_no_cx = q
            break

    # fmt: off
    ambiguous_cx = noise_type(
        # CX(*cx_qubits)
        (
            0.5,  # prob
            np.asarray([
                1, 0, 0, 0,
                0, 0, 0, 0,
                0, 0, 0, 1,
                0, 0, 0, 0,
            ]) / np.sqrt(2),
        ),
        # CX(*cx_qubits)
        (
            0.5,  # prob
            np.asarray([
                0, 0, 0, 0,
                0, 1, 0, 0,
                0, 0, 0, 0,
                0, 0, 1, 0,
            ]) / np.sqrt(2),
        ),
        num_qubits=2,
    )
    # fmt: on
    cirq_circuit = cirq.Circuit(
        cirq.X(cx_qubits[0]) ** 0.5,
        cirq.X(q_no_cx),
        ambiguous_cx.on(*cx_qubits),
    )

    possible_circuits = [
        cirq.Circuit(cirq.X(cx_qubits[0]) ** 0.5, cirq.X(q_no_cx), cx)
        # Extract the operators from the mixture to construct trajectories.
        for cx in [step.on(*cx_qubits) for step in ambiguous_cx.steps()]
    ]
    possible_states = [
        cirq.Simulator().simulate(pc).state_vector() for pc in possible_circuits
    ]
    # Since some "gates" were non-unitary, we must normalize.
    possible_states = [ps / np.linalg.norm(ps) for ps in possible_states]

    # Minimize flaky tests with a fixed seed.
    qsimSim = qsimcirq.QSimSimulator(seed=1)
    result_hist = [0] * len(possible_states)
    run_count = 20
    for _ in range(run_count):
        result = qsimSim.simulate(cirq_circuit, qubit_order=qs)
        for i, ps in enumerate(possible_states):
            if cirq.allclose_up_to_global_phase(result.state_vector(), ps):
                result_hist[i] += 1
                break

    # Each observed result should match one of the possible_results.
    assert sum(result_hist) == run_count
    # Over 20 runs, it's reasonable to expect both outcomes.
    assert all(result_count > 0 for result_count in result_hist)


def test_noise_aggregation():
    q0 = cirq.LineQubit(0)
    # damp_prob is set high to minimize test variance.
    # Even with this setting, estimation of states and expectation values from
    # noisy circuits is highly variable, so this test uses wide tolerances.
    damp_prob = 0.4
    circuit = cirq.Circuit(
        cirq.X(q0),
        cirq.amplitude_damp(gamma=damp_prob).on(q0),
    )
    psum1 = cirq.Z(q0)
    psum2 = cirq.X(q0)

    # Test expectation value aggregation over repetitions of a noisy circuit.
    # Repetitions are handled in C++, so overhead costs are minimal.
    qsim_options = qsimcirq.QSimOptions(ev_noisy_repetitions=10000)
    qsim_simulator = qsimcirq.QSimSimulator(qsim_options=qsim_options, seed=1)
    qsim_evs = qsim_simulator.simulate_expectation_values(circuit, [psum1, psum2])
    assert len(qsim_evs) == 2

    # <Z> = (-1) * (probability of |1>) + 1 * (probability of |0>)
    # For damp_prob = 0.4, <Z> == -0.2
    damped_zval = damp_prob - (1 - damp_prob)
    expected_evs = [damped_zval, 0]
    assert cirq.approx_eq(qsim_evs, expected_evs, atol=0.05)


def test_noise_model():
    q0, q1 = cirq.LineQubit.range(2)

    circuit = cirq.Circuit(cirq.X(q0), cirq.CNOT(q0, q1), cirq.measure(q0, q1, key="m"))
    quiet_sim = qsimcirq.QSimSimulator()
    quiet_results = quiet_sim.run(circuit, repetitions=100)
    assert quiet_results.histogram(key="m")[0b11] == 100

    class ReadoutError(cirq.NoiseModel):
        def noisy_operation(self, operation: "cirq.Operation") -> "cirq.OP_TREE":
            if isinstance(operation.gate, cirq.MeasurementGate):
                return [cirq.X.on_each(*operation.qubits), operation]
            return [operation]

    noisy_sim = qsimcirq.QSimSimulator(noise=ReadoutError())
    noisy_results = noisy_sim.run(circuit, repetitions=100)
    # ReadoutError will flip both qubits.
    assert noisy_results.histogram(key="m")[0b00] == 100

    noisy_state = noisy_sim.simulate(circuit)
    assert cirq.approx_eq(noisy_state.state_vector(), [1, 0, 0, 0])

    obs = cirq.Z(q0) + cirq.Z(q1)
    noisy_evs = noisy_sim.simulate_expectation_values(
        circuit,
        observables=obs,
        permit_terminal_measurements=True,
    )
    assert noisy_evs == [2]


def test_multi_qubit_fusion():
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    qubits = [q0, q1, q2, q3]
    cirq_circuit = cirq.Circuit(
        cirq.CX(q0, q1),
        cirq.X(q2) ** 0.5,
        cirq.Y(q3) ** 0.5,
        cirq.CX(q0, q2),
        cirq.T(q1),
        cirq.T(q3),
        cirq.CX(q1, q2),
        cirq.X(q3) ** 0.5,
        cirq.Y(q0) ** 0.5,
        cirq.CX(q1, q3),
        cirq.T(q0),
        cirq.T(q2),
        cirq.CX(q2, q3),
        cirq.X(q0) ** 0.5,
        cirq.Y(q1) ** 0.5,
    )

    options = qsimcirq.QSimOptions(max_fused_gate_size=2)
    qsimSim = qsimcirq.QSimSimulator(qsim_options=options)
    result_2q_fusion = qsimSim.simulate(cirq_circuit, qubit_order=qubits)

    options.max_fused_gate_size = 4
    qsimSim = qsimcirq.QSimSimulator(qsim_options=options)
    result_4q_fusion = qsimSim.simulate(cirq_circuit, qubit_order=qubits)
    assert cirq.linalg.allclose_up_to_global_phase(
        result_2q_fusion.state_vector(), result_4q_fusion.state_vector()
    )


@pytest.mark.parametrize("mode", ["noiseless", "noisy"])
def test_cirq_qsim_simulate_random_unitary(mode: str):
    q0, q1 = cirq.LineQubit.range(2)
    options = qsimcirq.QSimOptions(cpu_threads=16, verbosity=0)
    qsimSim = qsimcirq.QSimSimulator(qsim_options=options)
    for i in range(10):
        random_circuit = cirq.testing.random_circuit(
            qubits=[q0, q1], n_moments=8, op_density=0.99, random_state=i
        )

        random_circuit = cirq.optimize_for_target_gateset(
            random_circuit, gateset=cirq.CZTargetGateset()
        )
        random_circuit = cirq.expand_composite(random_circuit)
        if mode == "noisy":
            random_circuit.append(NoiseTrigger().on(q0))

        result = qsimSim.simulate(random_circuit, qubit_order=[q0, q1])
        assert result.state_vector().shape == (4,)

        cirqSim = cirq.Simulator()
        cirq_result = cirqSim.simulate(random_circuit, qubit_order=[q0, q1])
        # When using rotation gates such as S, qsim may add a global phase relative
        # to other simulators. This is fine, as the result is equivalent.
        assert cirq.linalg.allclose_up_to_global_phase(
            result.state_vector(), cirq_result.state_vector(), atol=1.0e-6
        )


def test_cirq_qsimh_simulate():
    # Pick qubits.
    a, b = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]

    # Create a circuit
    cirq_circuit = cirq.Circuit(cirq.CNOT(a, b), cirq.CNOT(b, a), cirq.X(a))

    qsimh_options = {"k": [0], "w": 0, "p": 1, "r": 1}
    qsimhSim = qsimcirq.QSimhSimulator(qsimh_options)
    result = qsimhSim.compute_amplitudes(
        cirq_circuit, bitstrings=[0b00, 0b01, 0b10, 0b11]
    )
    assert np.allclose(result, [0j, 0j, (1 + 0j), 0j])


def test_qsim_input_state():
    for num_qubits in range(1, 8):
        size = 2**num_qubits
        qubits = cirq.LineQubit.range(num_qubits)
        circuit = cirq.Circuit()

        for k in range(num_qubits):
            circuit.append(cirq.H(qubits[k]))

        qsimSim = qsimcirq.QSimSimulator()
        initial_state = np.asarray([np.sqrt(1.0 / size)] * size, dtype=np.complex64)
        result = qsimSim.simulate(circuit, initial_state=initial_state)
        state_vector = result.state_vector()

        assert result.state_vector().shape == (size,)
        assert cirq.approx_eq(state_vector[0], 1, atol=1e-6)

        for i in range(1, size):
            assert cirq.approx_eq(state_vector[i], 0, atol=1e-6)


def test_qsim_gpu_unavailable():
    if qsimcirq.qsim_gpu is not None:
        pytest.skip("GPU is available; skipping test.")

    # Attempt to create a simulator with GPU support.
    gpu_options = qsimcirq.QSimOptions(use_gpu=True)
    with pytest.raises(
        ValueError,
        match="GPU execution requested, but not supported",
    ):
        _ = qsimcirq.QSimSimulator(qsim_options=gpu_options)


def test_cirq_qsim_gpu_amplitudes():
    if qsimcirq.qsim_gpu is None:
        pytest.skip("GPU is not available for testing.")
    # Pick qubits.
    a, b = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]

    # Create a circuit
    cirq_circuit = cirq.Circuit(cirq.CNOT(a, b), cirq.CNOT(b, a), cirq.X(a))

    # Enable GPU acceleration.
    gpu_options = qsimcirq.QSimOptions(use_gpu=True)
    qsimGpuSim = qsimcirq.QSimSimulator(qsim_options=gpu_options)
    result = qsimGpuSim.compute_amplitudes(
        cirq_circuit, bitstrings=[0b00, 0b01, 0b10, 0b11]
    )
    assert np.allclose(result, [0j, 0j, (1 + 0j), 0j])


def test_cirq_qsim_gpu_simulate():
    if qsimcirq.qsim_gpu is None:
        pytest.skip("GPU is not available for testing.")
    # Pick qubits.
    a, b = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]

    # Create a circuit
    cirq_circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.X(b))

    # Enable GPU acceleration.
    gpu_options = qsimcirq.QSimOptions(use_gpu=True)
    qsimGpuSim = qsimcirq.QSimSimulator(qsim_options=gpu_options)
    result = qsimGpuSim.simulate(cirq_circuit)
    assert result.state_vector().shape == (4,)

    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate(cirq_circuit)
    assert cirq.linalg.allclose_up_to_global_phase(
        result.state_vector(), cirq_result.state_vector(), atol=1.0e-6
    )


def test_cirq_qsim_gpu_expectation_values():
    if qsimcirq.qsim_gpu is None:
        pytest.skip("GPU is not available for testing.")
    # Pick qubits.
    a, b = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]

    # Create a circuit
    cirq_circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.X(b))
    obs = [cirq.Z(a) * cirq.Z(b)]

    # Enable GPU acceleration.
    gpu_options = qsimcirq.QSimOptions(use_gpu=True)
    qsimGpuSim = qsimcirq.QSimSimulator(qsim_options=gpu_options)
    result = qsimGpuSim.simulate_expectation_values(cirq_circuit, obs)

    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate_expectation_values(cirq_circuit, obs)
    assert np.allclose(result, cirq_result)


def test_cirq_qsim_gpu_input_state():
    if qsimcirq.qsim_gpu is None:
        pytest.skip("GPU is not available for testing.")
    # Pick qubits.
    a, b = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]

    # Create a circuit
    cirq_circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.X(b))

    # Enable GPU acceleration.
    gpu_options = qsimcirq.QSimOptions(use_gpu=True)
    qsimGpuSim = qsimcirq.QSimSimulator(qsim_options=gpu_options)
    initial_state = np.asarray([0.5] * 4, dtype=np.complex64)
    result = qsimGpuSim.simulate(cirq_circuit, initial_state=initial_state)
    assert result.state_vector().shape == (4,)

    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate(cirq_circuit, initial_state=initial_state)
    assert cirq.linalg.allclose_up_to_global_phase(
        result.state_vector(), cirq_result.state_vector(), atol=1.0e-6
    )


def test_qsim_gpu_input_state():
    if qsimcirq.qsim_gpu is None:
        pytest.skip("GPU is not available for testing.")

    for num_qubits in range(1, 8):
        size = 2**num_qubits
        qubits = cirq.LineQubit.range(num_qubits)
        circuit = cirq.Circuit()

        for k in range(num_qubits):
            circuit.append(cirq.H(qubits[k]))

        # Enable GPU acceleration.
        gpu_options = qsimcirq.QSimOptions(use_gpu=True)
        qsimGpuSim = qsimcirq.QSimSimulator(qsim_options=gpu_options)
        initial_state = np.asarray([np.sqrt(1.0 / size)] * size, dtype=np.complex64)
        result = qsimGpuSim.simulate(circuit, initial_state=initial_state)
        state_vector = result.state_vector()

        assert result.state_vector().shape == (size,)
        assert cirq.approx_eq(state_vector[0], 1, atol=1e-6)

        for i in range(1, size):
            assert cirq.approx_eq(state_vector[i], 0, atol=1e-6)


def _device_state_to_numpy(device_state):
    """Copies a __cuda_array_interface__ buffer back to host via CuPy."""
    cupy = pytest.importorskip("cupy")
    return cupy.asnumpy(cupy.asarray(device_state))


def _build_asymmetric_entangled_circuit(qubits):
    """Builds a dense, permutation-asymmetric circuit for state-vector checks."""
    circuit = cirq.Circuit()
    for index, qubit in enumerate(qubits):
        circuit.append(cirq.rx(0.31 * (index + 1)).on(qubit))
        circuit.append(cirq.ry(0.47 * (index + 1)).on(qubit))
    for left, right in zip(qubits[:-1], qubits[1:]):
        circuit.append(cirq.CZ(left, right))
    for index, qubit in enumerate(qubits):
        circuit.append(cirq.rz(0.23 * (index + 1)).on(qubit))
        circuit.append(cirq.H(qubit))
    return circuit


def test_simulate_into_device_array_requires_gpu():
    cpu_sim = qsimcirq.QSimSimulator()
    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b))
    with pytest.raises(ValueError, match="requires GPU execution"):
        cpu_sim.simulate_into_device_array(circuit)


def test_cirq_qsim_gpu_simulate_into_device_array():
    if qsimcirq.qsim_gpu is None:
        pytest.skip("GPU is not available for testing.")
    pytest.importorskip("cupy")

    qubits = cirq.LineQubit.range(5)
    circuit = _build_asymmetric_entangled_circuit(qubits)

    gpu_options = qsimcirq.QSimOptions(use_gpu=True)
    sim = qsimcirq.QSimSimulator(qsim_options=gpu_options)

    _, device_state, qubit_order = sim.simulate_into_device_array(circuit)

    interface = device_state.__cuda_array_interface__
    assert interface["shape"] == (2 ** len(qubits),)
    assert interface["typestr"] == "<c8"
    assert interface["version"] == 3
    assert interface["data"][0] != 0
    # The buffer is deliberately exported as writable.
    assert interface["data"][1] is False
    assert device_state.num_qubits == len(qubits)

    expected = (
        cirq.Simulator().simulate(circuit, qubit_order=qubit_order).final_state_vector
    )
    actual = _device_state_to_numpy(device_state)
    assert np.allclose(actual, expected, atol=1e-6)


def test_cirq_qsim_gpu_simulate_into_device_array_with_input_state():
    if qsimcirq.qsim_gpu is None:
        pytest.skip("GPU is not available for testing.")
    pytest.importorskip("cupy")

    num_qubits = 4
    size = 2**num_qubits
    qubits = cirq.LineQubit.range(num_qubits)
    circuit = cirq.Circuit(cirq.H.on_each(*qubits))

    gpu_options = qsimcirq.QSimOptions(use_gpu=True)
    sim = qsimcirq.QSimSimulator(qsim_options=gpu_options)
    initial_state = np.asarray([np.sqrt(1.0 / size)] * size, dtype=np.complex64)

    _, device_state, _ = sim.simulate_into_device_array(
        circuit, initial_state=initial_state
    )
    state_vector = _device_state_to_numpy(device_state)

    assert cirq.approx_eq(state_vector[0], 1, atol=1e-6)
    for i in range(1, size):
        assert cirq.approx_eq(state_vector[i], 0, atol=1e-6)


def test_cirq_qsim_gpu_simulate_into_device_array_with_non_contiguous_input_state():
    if qsimcirq.qsim_gpu is None:
        pytest.skip("GPU is not available for testing.")
    pytest.importorskip("cupy")

    num_qubits = 2
    qubits = cirq.LineQubit.range(num_qubits)
    circuit = cirq.Circuit(cirq.H.on_each(*qubits))

    gpu_options = qsimcirq.QSimOptions(use_gpu=True)
    sim = qsimcirq.QSimSimulator(qsim_options=gpu_options)

    # Create non-contiguous sliced initial_state array
    full_array = np.zeros(8, dtype=np.complex64)
    full_array[0] = 0.5
    full_array[2] = 0.5
    full_array[4] = 0.5
    full_array[6] = 0.5
    initial_state_strided = full_array[::2]
    assert not initial_state_strided.flags.c_contiguous

    _, device_state, _ = sim.simulate_into_device_array(
        circuit, initial_state=initial_state_strided
    )
    state_vector = _device_state_to_numpy(device_state)

    assert cirq.approx_eq(state_vector[0], 1, atol=1e-6)
    for i in range(1, 4):
        assert cirq.approx_eq(state_vector[i], 0, atol=1e-6)


def test_device_state_vector_free():
    if qsimcirq.qsim_gpu is None:
        pytest.skip("GPU is not available for testing.")

    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b))
    gpu_options = qsimcirq.QSimOptions(use_gpu=True)
    sim = qsimcirq.QSimSimulator(qsim_options=gpu_options)

    _, device_state, _ = sim.simulate_into_device_array(circuit)
    assert not device_state.is_freed
    device_state.free()
    assert device_state.is_freed
    # free() is idempotent.
    device_state.free()
    with pytest.raises(RuntimeError, match="has been freed"):
        _ = device_state.__cuda_array_interface__
    with pytest.raises(RuntimeError, match="has been freed"):
        _ = device_state.num_qubits


def _total_free_device_memory(cupy):
    """Returns the free memory summed over all visible devices, in bytes."""
    total = 0
    for device_id in range(cupy.cuda.runtime.getDeviceCount()):
        with cupy.cuda.Device(device_id):
            cupy.cuda.runtime.deviceSynchronize()
            total += cupy.cuda.runtime.memGetInfo()[0]
    return total


@pytest.mark.parametrize("use_device_array", [False, True])
@pytest.mark.parametrize(
    "gpu_mode, module_name",
    [(0, "qsim_gpu"), (1, "qsim_custatevec"), (2, "qsim_custatevecex")],
)
def test_gpu_simulation_releases_device_memory(gpu_mode, module_name, use_device_array):
    if getattr(qsimcirq, module_name) is None:
        pytest.skip(f"qsimcirq.{module_name} is not available for testing.")
    if int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1")) > 1:
        # Free device memory is shared by all processes using the GPU, so
        # other test workers would disturb the measurement.
        pytest.skip("Needs exclusive use of the GPU; run without pytest -n.")
    cupy = pytest.importorskip("cupy")
    if use_device_array and gpu_mode >= 2 and cupy.cuda.runtime.getDeviceCount() > 1:
        pytest.skip(
            "simulate_into_device_array rejects multi-GPU cuStateVecEx runs "
            "before simulation."
        )

    num_qubits = 22
    state_bytes = np.dtype(np.complex64).itemsize * 2**num_qubits
    circuit = _build_asymmetric_entangled_circuit(cirq.LineQubit.range(num_qubits))
    options = qsimcirq.QSimOptions(use_gpu=True, gpu_mode=gpu_mode)
    sim = qsimcirq.QSimSimulator(qsim_options=options)

    if use_device_array:
        # The first run lets the backend finish its one-time initialization.
        _, warmup_state, _ = sim.simulate_into_device_array(circuit)
        warmup_state.free()
        del warmup_state

        free_before = _total_free_device_memory(cupy)
        # Keep freed DeviceStateVector objects referenced until after the memory
        # check so Python garbage collection cannot mask a broken free().
        kept = []
        num_runs = 10
        for _ in range(num_runs):
            free_before_run = _total_free_device_memory(cupy)
            _, device_state, _ = sim.simulate_into_device_array(circuit)
            free_while_alive = _total_free_device_memory(cupy)
            allocated = free_before_run - free_while_alive
            assert allocated >= state_bytes // 2, (
                f"Expected at least {state_bytes // 2} B of device memory to "
                f"be allocated before free(), observed {allocated} B."
            )
            device_state.free()
            kept.append(device_state)

        lost = free_before - _total_free_device_memory(cupy)
        # Fails if free() does not release memory (objects are still in `kept`).
        assert lost < num_runs * state_bytes // 2, (
            f"{lost} B of device memory lost over {num_runs} runs; "
            f"one state is {state_bytes} B."
        )
        assert len(kept) == num_runs
    else:
        # The first run lets the backend finish its one-time initialization.
        sim.simulate(circuit)
        free_before = _total_free_device_memory(cupy)
        num_runs = 10
        for _ in range(num_runs):
            sim.simulate(circuit)
        lost = free_before - _total_free_device_memory(cupy)
        # Fails if the runs leak half a state or more each, on average.
        assert lost < num_runs * state_bytes // 2, (
            f"{lost} B of device memory lost over {num_runs} runs; "
            f"one state is {state_bytes} B."
        )


def test_cirq_qsim_gpu_noisy_simulate_into_device_array():
    if qsimcirq.qsim_gpu is None:
        pytest.skip("GPU is not available for testing.")
    pytest.importorskip("cupy")

    # bit_flip(p=1) is a channel, so this circuit takes the trajectory
    # (qtrajectory_simulate_fullstate_device) code path, but its effect is a
    # deterministic X and the final state is seed-independent.
    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.H(a), cirq.bit_flip(p=1.0).on(b))

    gpu_options = qsimcirq.QSimOptions(use_gpu=True)
    sim = qsimcirq.QSimSimulator(qsim_options=gpu_options)

    _, device_state, _ = sim.simulate_into_device_array(circuit)
    state_vector = _device_state_to_numpy(device_state)

    expected = np.zeros(4, dtype=np.complex64)
    expected[0b01] = expected[0b11] = 1 / np.sqrt(2)
    assert np.allclose(state_vector, expected, atol=1e-6)
    assert np.isclose(np.sum(np.abs(state_vector) ** 2), 1.0, atol=1e-6)


def test_cirq_qsim_custatevec_simulate_into_device_array():
    if qsimcirq.qsim_custatevec is None:
        pytest.skip("cuStateVec library is not available for testing.")
    pytest.importorskip("cupy")

    qubits = cirq.LineQubit.range(5)
    circuit = _build_asymmetric_entangled_circuit(qubits)

    custatevec_options = qsimcirq.QSimOptions(use_gpu=True, gpu_mode=1)
    sim = qsimcirq.QSimSimulator(qsim_options=custatevec_options)

    _, device_state, qubit_order = sim.simulate_into_device_array(circuit)

    expected = (
        cirq.Simulator().simulate(circuit, qubit_order=qubit_order).final_state_vector
    )
    actual = _device_state_to_numpy(device_state)
    assert np.allclose(actual, expected, atol=1e-6)


def test_cirq_qsim_custatevecex_simulate_into_device_array():
    if qsimcirq.qsim_custatevecex is None:
        pytest.skip("cuStateVecEx library is not available for testing.")
    cupy = pytest.importorskip("cupy")

    qubits = cirq.LineQubit.range(5)
    circuit = _build_asymmetric_entangled_circuit(qubits)

    custatevecex_options = qsimcirq.QSimOptions(use_gpu=True, gpu_mode=2)
    sim = qsimcirq.QSimSimulator(qsim_options=custatevecex_options)

    if cupy.cuda.runtime.getDeviceCount() > 1:
        # With gpu_mode=2, cuStateVecEx spreads the state across all visible
        # devices; there is no single contiguous device buffer to expose, so
        # simulate_into_device_array fails immediately before simulating.
        with pytest.raises(RuntimeError, match="no single contiguous device buffer"):
            sim.simulate_into_device_array(circuit)
    else:
        _, device_state, qubit_order = sim.simulate_into_device_array(circuit)
        expected = (
            cirq.Simulator()
            .simulate(circuit, qubit_order=qubit_order)
            .final_state_vector
        )
        actual = _device_state_to_numpy(device_state)
        assert np.allclose(actual, expected, atol=1e-6)


def test_cirq_qsim_custatevec_amplitudes():
    if qsimcirq.qsim_custatevec is None:
        pytest.skip("cuStateVec library is not available for testing.")
    # Pick qubits.
    a, b = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]

    # Create a circuit
    cirq_circuit = cirq.Circuit(cirq.CNOT(a, b), cirq.CNOT(b, a), cirq.X(a))

    # Enable GPU acceleration.
    custatevec_options = qsimcirq.QSimOptions(use_gpu=True, gpu_mode=1)
    qsimGpuSim = qsimcirq.QSimSimulator(qsim_options=custatevec_options)
    result = qsimGpuSim.compute_amplitudes(
        cirq_circuit, bitstrings=[0b00, 0b01, 0b10, 0b11]
    )
    assert np.allclose(result, [0j, 0j, (1 + 0j), 0j])


def test_cirq_qsim_custatevec_simulate():
    if qsimcirq.qsim_custatevec is None:
        pytest.skip("cuStateVec library is not available for testing.")
    # Pick qubits.
    a, b = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]

    # Create a circuit
    cirq_circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.X(b))

    # Enable GPU acceleration.
    custatevec_options = qsimcirq.QSimOptions(use_gpu=True, gpu_mode=1)
    qsimGpuSim = qsimcirq.QSimSimulator(qsim_options=custatevec_options)
    result = qsimGpuSim.simulate(cirq_circuit)
    assert result.state_vector().shape == (4,)

    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate(cirq_circuit)
    assert cirq.linalg.allclose_up_to_global_phase(
        result.state_vector(), cirq_result.state_vector(), atol=1.0e-6
    )


def test_cirq_qsim_custatevec_expectation_values():
    if qsimcirq.qsim_custatevec is None:
        pytest.skip("cuStateVec library is not available for testing.")
    # Pick qubits.
    a, b = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]

    # Create a circuit
    cirq_circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.X(b))
    obs = [cirq.Z(a) * cirq.Z(b)]

    # Enable GPU acceleration.
    custatevec_options = qsimcirq.QSimOptions(use_gpu=True, gpu_mode=1)
    qsimGpuSim = qsimcirq.QSimSimulator(qsim_options=custatevec_options)
    result = qsimGpuSim.simulate_expectation_values(cirq_circuit, obs)

    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate_expectation_values(cirq_circuit, obs)
    assert np.allclose(result, cirq_result)


def test_cirq_qsim_custatevec_input_state():
    if qsimcirq.qsim_custatevec is None:
        pytest.skip("cuStateVec library is not available for testing.")
    # Pick qubits.
    a, b = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]

    # Create a circuit
    cirq_circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.X(b))

    # Enable GPU acceleration.
    custatevec_options = qsimcirq.QSimOptions(use_gpu=True, gpu_mode=1)
    qsimGpuSim = qsimcirq.QSimSimulator(qsim_options=custatevec_options)
    initial_state = np.asarray([0.5] * 4, dtype=np.complex64)
    result = qsimGpuSim.simulate(cirq_circuit, initial_state=initial_state)
    assert result.state_vector().shape == (4,)

    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate(cirq_circuit, initial_state=initial_state)
    assert cirq.linalg.allclose_up_to_global_phase(
        result.state_vector(), cirq_result.state_vector(), atol=1.0e-6
    )


def test_qsim_custatevec_input_state():
    if qsimcirq.qsim_custatevec is None:
        pytest.skip("cuStateVec library is not available for testing.")

    for num_qubits in range(1, 8):
        size = 2**num_qubits
        qubits = cirq.LineQubit.range(num_qubits)
        circuit = cirq.Circuit()

        for k in range(num_qubits):
            circuit.append(cirq.H(qubits[k]))

        # Enable GPU acceleration.
        custatevec_options = qsimcirq.QSimOptions(use_gpu=True, gpu_mode=1)
        qsimGpuSim = qsimcirq.QSimSimulator(qsim_options=custatevec_options)
        initial_state = np.asarray([np.sqrt(1.0 / size)] * size, dtype=np.complex64)
        result = qsimGpuSim.simulate(circuit, initial_state=initial_state)
        state_vector = result.state_vector()

        assert result.state_vector().shape == (size,)
        assert cirq.approx_eq(state_vector[0], 1, atol=1e-6)

        for i in range(1, size):
            assert cirq.approx_eq(state_vector[i], 0, atol=1e-6)


def test_cirq_qsim_custatevecex_amplitudes():
    if qsimcirq.qsim_custatevecex is None:
        pytest.skip("cuStateVecEx library is not available for testing.")
    # Pick qubits.
    a, b = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]

    # Create a circuit
    cirq_circuit = cirq.Circuit(cirq.CNOT(a, b), cirq.CNOT(b, a), cirq.X(a))

    # Enable GPU acceleration.
    custatevecex_options = qsimcirq.QSimOptions(use_gpu=True, gpu_mode=2)
    qsimGpuSim = qsimcirq.QSimSimulator(qsim_options=custatevecex_options)
    result = qsimGpuSim.compute_amplitudes(
        cirq_circuit, bitstrings=[0b00, 0b01, 0b10, 0b11]
    )
    assert np.allclose(result, [0j, 0j, (1 + 0j), 0j])


def test_cirq_qsim_custatevecex_simulate():
    if qsimcirq.qsim_custatevecex is None:
        pytest.skip("cuStateVecEx library is not available for testing.")
    # Pick qubits.
    a, b = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]

    # Create a circuit
    cirq_circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.X(b))

    # Enable GPU acceleration.
    custatevecex_options = qsimcirq.QSimOptions(use_gpu=True, gpu_mode=2)
    qsimGpuSim = qsimcirq.QSimSimulator(qsim_options=custatevecex_options)
    result = qsimGpuSim.simulate(cirq_circuit)
    assert result.state_vector().shape == (4,)

    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate(cirq_circuit)
    assert cirq.linalg.allclose_up_to_global_phase(
        result.state_vector(), cirq_result.state_vector(), atol=1.0e-6
    )


def test_cirq_qsim_custatevecex_expectation_values():
    if qsimcirq.qsim_custatevecex is None:
        pytest.skip("cuStateVecEx library is not available for testing.")
    # Pick qubits.
    a, b = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]

    # Create a circuit
    cirq_circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.X(b))
    obs = [cirq.Z(a) * cirq.Z(b)]

    # Enable GPU acceleration.
    custatevecex_options = qsimcirq.QSimOptions(use_gpu=True, gpu_mode=2)
    qsimGpuSim = qsimcirq.QSimSimulator(qsim_options=custatevecex_options)
    result = qsimGpuSim.simulate_expectation_values(cirq_circuit, obs)

    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate_expectation_values(cirq_circuit, obs)
    assert np.allclose(result, cirq_result)


def test_cirq_qsim_custatevecex_input_state():
    if qsimcirq.qsim_custatevecex is None:
        pytest.skip("cuStateVecEx library is not available for testing.")
    # Pick qubits.
    a, b = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]

    # Create a circuit
    cirq_circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.X(b))

    # Enable GPU acceleration.
    custatevecex_options = qsimcirq.QSimOptions(use_gpu=True, gpu_mode=2)
    qsimGpuSim = qsimcirq.QSimSimulator(qsim_options=custatevecex_options)
    initial_state = np.asarray([0.5] * 4, dtype=np.complex64)
    result = qsimGpuSim.simulate(cirq_circuit, initial_state=initial_state)
    assert result.state_vector().shape == (4,)

    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate(cirq_circuit, initial_state=initial_state)
    assert cirq.linalg.allclose_up_to_global_phase(
        result.state_vector(), cirq_result.state_vector(), atol=1.0e-6
    )


def test_qsim_custatevecex_input_state():
    if qsimcirq.qsim_custatevecex is None:
        pytest.skip("cuStateVecEx library is not available for testing.")

    for num_qubits in range(1, 8):
        size = 2**num_qubits
        qubits = cirq.LineQubit.range(num_qubits)
        circuit = cirq.Circuit()

        for k in range(num_qubits):
            circuit.append(cirq.H(qubits[k]))

        # Enable GPU acceleration.
        custatevecex_options = qsimcirq.QSimOptions(use_gpu=True, gpu_mode=2)
        qsimGpuSim = qsimcirq.QSimSimulator(qsim_options=custatevecex_options)
        initial_state = np.asarray([np.sqrt(1.0 / size)] * size, dtype=np.complex64)
        result = qsimGpuSim.simulate(circuit, initial_state=initial_state)
        state_vector = result.state_vector()

        assert result.state_vector().shape == (size,)
        assert cirq.approx_eq(state_vector[0], 1, atol=1e-6)

        for i in range(1, size):
            assert cirq.approx_eq(state_vector[i], 0, atol=1e-6)


def test_cirq_qsim_old_options():
    old_options = {"f": 3, "t": 4, "r": 100, "v": 1}
    old_sim = qsimcirq.QSimSimulator(qsim_options=old_options)

    new_options = qsimcirq.QSimOptions(
        max_fused_gate_size=3,
        cpu_threads=4,
        ev_noisy_repetitions=100,
        verbosity=1,
    )
    new_sim = qsimcirq.QSimSimulator(qsim_options=new_options)
    assert new_sim.qsim_options == old_sim.qsim_options


def test_cirq_qsim_params():
    qubit = cirq.GridQubit(0, 0)

    circuit = cirq.Circuit(cirq.X(qubit) ** sympy.Symbol("beta"))
    params = cirq.ParamResolver({"beta": 0.5})

    simulator = cirq.Simulator()
    cirq_result = simulator.simulate(circuit, param_resolver=params)

    qsim_simulator = qsimcirq.QSimSimulator()
    qsim_result = qsim_simulator.simulate(circuit, param_resolver=params)

    assert cirq.linalg.allclose_up_to_global_phase(
        qsim_result.state_vector(), cirq_result.state_vector()
    )


def test_cirq_qsim_all_supported_gates():
    q0 = cirq.GridQubit(1, 1)
    q1 = cirq.GridQubit(1, 0)
    q2 = cirq.GridQubit(0, 1)
    q3 = cirq.GridQubit(0, 0)

    circuit = cirq.Circuit(
        cirq.Moment(
            cirq.H(q0),
            cirq.H(q1),
            cirq.H(q2),
            cirq.H(q3),
        ),
        cirq.Moment(
            cirq.T(q0),
            cirq.T(q1),
            cirq.T(q2),
            cirq.T(q3),
        ),
        cirq.Moment(
            cirq.CZPowGate(exponent=0.7, global_shift=0.2)(q0, q1),
            cirq.CXPowGate(exponent=1.2, global_shift=0.4)(q2, q3),
        ),
        cirq.Moment(
            cirq.XPowGate(exponent=0.3, global_shift=1.1)(q0),
            cirq.YPowGate(exponent=0.4, global_shift=1)(q1),
            cirq.ZPowGate(exponent=0.5, global_shift=0.9)(q2),
            cirq.HPowGate(exponent=0.6, global_shift=0.8)(q3),
        ),
        cirq.Moment(
            cirq.CX(q0, q2),
            cirq.CZ(q1, q3),
        ),
        cirq.Moment(
            cirq.X(q0),
            cirq.Y(q1),
            cirq.Z(q2),
            cirq.S(q3),
        ),
        cirq.Moment(
            cirq.XXPowGate(exponent=0.4, global_shift=0.7)(q0, q1),
            cirq.YYPowGate(exponent=0.8, global_shift=0.5)(q2, q3),
        ),
        cirq.Moment(cirq.I(q0), cirq.I(q1), cirq.IdentityGate(2)(q2, q3)),
        cirq.Moment(
            cirq.rx(0.7)(q0),
            cirq.ry(0.2)(q1),
            cirq.rz(0.4)(q2),
            cirq.PhasedXPowGate(phase_exponent=0.8, exponent=0.6, global_shift=0.3)(q3),
        ),
        cirq.Moment(
            cirq.ZZPowGate(exponent=0.3, global_shift=1.3)(q0, q2),
            cirq.ISwapPowGate(exponent=0.6, global_shift=1.2)(q1, q3),
        ),
        cirq.Moment(
            cirq.XPowGate(exponent=0.1, global_shift=0.9)(q0),
            cirq.YPowGate(exponent=0.2, global_shift=1)(q1),
            cirq.ZPowGate(exponent=0.3, global_shift=1.1)(q2),
            cirq.HPowGate(exponent=0.4, global_shift=1.2)(q3),
        ),
        cirq.Moment(
            cirq.SwapPowGate(exponent=0.2, global_shift=0.9)(q0, q1),
            cirq.PhasedISwapPowGate(phase_exponent=0.8, exponent=0.6)(q2, q3),
        ),
        cirq.Moment(
            cirq.PhasedXZGate(x_exponent=0.2, z_exponent=0.3, axis_phase_exponent=1.4)(
                q0
            ),
            cirq.T(q1),
            cirq.H(q2),
            cirq.S(q3),
        ),
        cirq.Moment(
            cirq.SWAP(q0, q2),
            cirq.XX(q1, q3),
        ),
        cirq.Moment(
            cirq.rx(0.8)(q0),
            cirq.ry(0.9)(q1),
            cirq.rz(1.2)(q2),
            cirq.T(q3),
        ),
        cirq.Moment(
            cirq.YY(q0, q1),
            cirq.ISWAP(q2, q3),
        ),
        cirq.Moment(
            cirq.T(q0),
            cirq.Z(q1),
            cirq.Y(q2),
            cirq.X(q3),
        ),
        cirq.Moment(
            cirq.FSimGate(0.3, 1.7)(q0, q2),
            cirq.ZZ(q1, q3),
        ),
        cirq.Moment(
            cirq.ry(1.3)(q0),
            cirq.rz(0.4)(q1),
            cirq.rx(0.7)(q2),
            cirq.S(q3),
        ),
        cirq.Moment(
            cirq.IdentityGate(4).on(q0, q1, q2, q3),
        ),
        cirq.Moment(
            cirq.CCZPowGate(exponent=0.7, global_shift=0.3)(q2, q0, q1),
        ),
        cirq.Moment(
            cirq.CCXPowGate(exponent=0.4, global_shift=0.6)(q3, q1, q0).controlled_by(
                q2, control_values=[0]
            ),
        ),
        cirq.Moment(
            cirq.rx(0.3)(q0),
            cirq.ry(0.5)(q1),
            cirq.rz(0.7)(q2),
            cirq.rx(0.9)(q3),
        ),
        cirq.Moment(
            cirq.TwoQubitDiagonalGate([0.1, 0.2, 0.3, 0.4])(q0, q1),
        ),
        cirq.Moment(
            cirq.ThreeQubitDiagonalGate([0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.2, 1.3])(
                q1, q2, q3
            ),
        ),
        cirq.Moment(
            cirq.CSwapGate()(q0, q3, q1),
        ),
        cirq.Moment(
            cirq.rz(0.6)(q0),
            cirq.rx(0.7)(q1),
            cirq.ry(0.8)(q2),
            cirq.rz(0.9)(q3),
        ),
        cirq.Moment(
            cirq.TOFFOLI(q3, q2, q0),
        ),
        cirq.Moment(
            cirq.FREDKIN(q1, q3, q2),
        ),
        cirq.Moment(
            cirq.MatrixGate(
                np.array(
                    [
                        [0, -0.5 - 0.5j, -0.5 - 0.5j, 0],
                        [0.5 - 0.5j, 0, 0, -0.5 + 0.5j],
                        [0.5 - 0.5j, 0, 0, 0.5 - 0.5j],
                        [0, -0.5 - 0.5j, 0.5 + 0.5j, 0],
                    ]
                )
            )(q0, q1),
            cirq.MatrixGate(
                np.array(
                    [
                        [0.5 - 0.5j, 0, 0, -0.5 + 0.5j],
                        [0, 0.5 - 0.5j, -0.5 + 0.5j, 0],
                        [0, -0.5 + 0.5j, -0.5 + 0.5j, 0],
                        [0.5 - 0.5j, 0, 0, 0.5 - 0.5j],
                    ]
                )
            )(q2, q3),
        ),
        cirq.Moment(
            cirq.MatrixGate(np.array([[1, 0], [0, 1j]]))(q0),
            cirq.MatrixGate(np.array([[0, -1j], [1j, 0]]))(q1),
            cirq.MatrixGate(np.array([[0, 1], [1, 0]]))(q2),
            cirq.MatrixGate(np.array([[1, 0], [0, -1]]))(q3),
        ),
        cirq.Moment(
            cirq.riswap(0.7)(q0, q1),
            cirq.givens(1.2)(q2, q3),
        ),
        cirq.Moment(
            cirq.H(q0),
            cirq.H(q1),
            cirq.H(q2),
            cirq.H(q3),
        ),
    )

    simulator = cirq.Simulator()
    cirq_result = simulator.simulate(circuit)

    qsim_simulator = qsimcirq.QSimSimulator()
    qsim_result = qsim_simulator.simulate(circuit)

    assert cirq.linalg.allclose_up_to_global_phase(
        qsim_result.state_vector(), cirq_result.state_vector(), atol=1e-5
    )


def test_cirq_qsim_global_shift():
    q0 = cirq.GridQubit(1, 1)
    q1 = cirq.GridQubit(1, 0)
    q2 = cirq.GridQubit(0, 1)
    q3 = cirq.GridQubit(0, 0)

    circuit = cirq.Circuit(
        cirq.Moment(
            cirq.H(q0),
            cirq.H(q1),
            cirq.H(q2),
            cirq.H(q3),
        ),
        cirq.Moment(
            cirq.CXPowGate(exponent=1, global_shift=0.7)(q0, q1),
            cirq.CZPowGate(exponent=1, global_shift=0.9)(q2, q3),
        ),
        cirq.Moment(
            cirq.XPowGate(exponent=1, global_shift=1.1)(q0),
            cirq.YPowGate(exponent=1, global_shift=1)(q1),
            cirq.ZPowGate(exponent=1, global_shift=0.9)(q2),
            cirq.HPowGate(exponent=1, global_shift=0.8)(q3),
        ),
        cirq.Moment(
            cirq.XXPowGate(exponent=1, global_shift=0.2)(q0, q1),
            cirq.YYPowGate(exponent=1, global_shift=0.3)(q2, q3),
        ),
        cirq.Moment(
            cirq.ZPowGate(exponent=0.25, global_shift=0.4)(q0),
            cirq.ZPowGate(exponent=0.5, global_shift=0.5)(q1),
            cirq.YPowGate(exponent=1, global_shift=0.2)(q2),
            cirq.ZPowGate(exponent=1, global_shift=0.3)(q3),
        ),
        cirq.Moment(
            cirq.ZZPowGate(exponent=1, global_shift=0.2)(q0, q1),
            cirq.SwapPowGate(exponent=1, global_shift=0.3)(q2, q3),
        ),
        cirq.Moment(
            cirq.XPowGate(exponent=1, global_shift=0)(q0),
            cirq.YPowGate(exponent=1, global_shift=0)(q1),
            cirq.ZPowGate(exponent=1, global_shift=0)(q2),
            cirq.HPowGate(exponent=1, global_shift=0)(q3),
        ),
        cirq.Moment(
            cirq.ISwapPowGate(exponent=1, global_shift=0.3)(q0, q1),
            cirq.ZZPowGate(exponent=1, global_shift=0.5)(q2, q3),
        ),
        cirq.Moment(
            cirq.ZPowGate(exponent=0.5, global_shift=0)(q0),
            cirq.ZPowGate(exponent=0.25, global_shift=0)(q1),
            cirq.XPowGate(exponent=0.9, global_shift=0)(q2),
            cirq.YPowGate(exponent=0.8, global_shift=0)(q3),
        ),
        cirq.Moment(
            cirq.CZPowGate(exponent=0.3, global_shift=0)(q0, q1),
            cirq.CXPowGate(exponent=0.4, global_shift=0)(q2, q3),
        ),
        cirq.Moment(
            cirq.ZPowGate(exponent=1.3, global_shift=0)(q0),
            cirq.HPowGate(exponent=0.8, global_shift=0)(q1),
            cirq.XPowGate(exponent=0.9, global_shift=0)(q2),
            cirq.YPowGate(exponent=0.4, global_shift=0)(q3),
        ),
        cirq.Moment(
            cirq.XXPowGate(exponent=0.8, global_shift=0)(q0, q1),
            cirq.YYPowGate(exponent=0.6, global_shift=0)(q2, q3),
        ),
        cirq.Moment(
            cirq.HPowGate(exponent=0.7, global_shift=0)(q0),
            cirq.ZPowGate(exponent=0.2, global_shift=0)(q1),
            cirq.YPowGate(exponent=0.3, global_shift=0)(q2),
            cirq.XPowGate(exponent=0.7, global_shift=0)(q3),
        ),
        cirq.Moment(
            cirq.ZZPowGate(exponent=0.1, global_shift=0)(q0, q1),
            cirq.SwapPowGate(exponent=0.6, global_shift=0)(q2, q3),
        ),
        cirq.Moment(
            cirq.XPowGate(exponent=0.4, global_shift=0)(q0),
            cirq.YPowGate(exponent=0.3, global_shift=0)(q1),
            cirq.ZPowGate(exponent=0.2, global_shift=0)(q2),
            cirq.HPowGate(exponent=0.1, global_shift=0)(q3),
        ),
        cirq.Moment(
            cirq.ISwapPowGate(exponent=1.3, global_shift=0)(q0, q1),
            cirq.CXPowGate(exponent=0.5, global_shift=0)(q2, q3),
        ),
        cirq.Moment(
            cirq.H(q0),
            cirq.H(q1),
            cirq.H(q2),
            cirq.H(q3),
        ),
    )

    simulator = cirq.Simulator()
    cirq_result = simulator.simulate(circuit)

    qsim_simulator = qsimcirq.QSimSimulator()
    qsim_result1 = qsim_simulator.simulate(circuit)

    assert cirq.linalg.allclose_up_to_global_phase(
        qsim_result1.state_vector(), cirq_result.state_vector()
    )

    qsim_simulator.qsim_options["z"] = True
    qsim_result2 = qsim_simulator.simulate(circuit)

    assert (qsim_result1.state_vector() == qsim_result2.state_vector()).all()

    qsim_simulator.qsim_options["z"] = False
    qsim_result3 = qsim_simulator.simulate(circuit)

    assert (qsim_result1.state_vector() == qsim_result3.state_vector()).all()


@pytest.mark.parametrize("mode", ["noiseless", "noisy"])
def test_cirq_qsim_circuit_memoization_compute_amplitudes(mode: str):
    """Verifies the correctness of simulator functions when
    circuit_memoization_size is set."""
    execution_repetitions = 3
    qsim_sim = qsimcirq.QSimSimulator(circuit_memoization_size=4)

    # Pick qubits.
    a, b, c, d = [
        cirq.GridQubit(0, 0),
        cirq.GridQubit(0, 1),
        cirq.GridQubit(1, 1),
        cirq.GridQubit(1, 0),
    ]

    # Create a circuit
    cirq_circuit = cirq.Circuit(
        cirq.X(a) ** 0.5,
        cirq.Y(b) ** 0.5,
        cirq.Z(c),
        cirq.CZ(a, d),
    )

    if mode == "noisy":
        cirq_circuit.append(NoiseTrigger().on(a))

    for _ in range(execution_repetitions):
        result = qsim_sim.compute_amplitudes(cirq_circuit, bitstrings=[0b0100, 0b1011])
        assert np.allclose(result, [0.5j, 0j])


@pytest.mark.parametrize("mode", ["noiseless", "noisy"])
def test_cirq_qsim_circuit_memoization_simulate(mode: str):
    execution_repetitions = 3
    qsim_sim = qsimcirq.QSimSimulator(circuit_memoization_size=4)
    cirq_sim = cirq.Simulator()

    # Pick qubits.
    a, b, c, d = [
        cirq.GridQubit(0, 0),
        cirq.GridQubit(0, 1),
        cirq.GridQubit(1, 1),
        cirq.GridQubit(1, 0),
    ]

    # Create a circuit.
    cirq_circuit = cirq.Circuit(
        cirq.Moment(
            cirq.X(a) ** 0.5,
            cirq.H(b),
            cirq.X(c),
            cirq.H(d),
        ),
        cirq.Moment(
            cirq.X(a) ** 0.5,
            cirq.CX(b, c),
            cirq.S(d),
        ),
        cirq.Moment(
            cirq.I(a),
            cirq.ISWAP(b, c),
        ),
    )

    if mode == "noisy":
        cirq_circuit.append(NoiseTrigger().on(a))

    cirq_result = cirq_sim.simulate(cirq_circuit, qubit_order=[a, b, c, d])
    for _ in range(execution_repetitions):
        result = qsim_sim.simulate(cirq_circuit, qubit_order=[a, b, c, d])
        assert result.state_vector().shape == (16,)
        assert cirq.linalg.allclose_up_to_global_phase(
            result.state_vector(), cirq_result.state_vector()
        )


@pytest.mark.parametrize("mode", ["noiseless", "noisy"])
def test_cirq_qsim_circuit_memoization_run(mode: str):
    execution_repetitions = 3
    qsim_sim = qsimcirq.QSimSimulator(circuit_memoization_size=4)

    # Pick qubits.
    a, b, c, d = [
        cirq.GridQubit(0, 0),
        cirq.GridQubit(0, 1),
        cirq.GridQubit(1, 1),
        cirq.GridQubit(1, 0),
    ]

    # Create a circuit
    cirq_circuit = cirq.Circuit(
        cirq.X(a) ** 0.5,
        cirq.Y(b) ** 0.5,
        cirq.Z(c),
        cirq.CZ(a, d),
        # measure qubits
        cirq.measure(a, key="ma"),
        cirq.measure(b, key="mb"),
        cirq.measure(c, key="mc"),
        cirq.measure(d, key="md"),
    )
    if mode == "noisy":
        cirq_circuit.append(NoiseTrigger().on(a))

    for _ in range(execution_repetitions):
        result = qsim_sim.run(cirq_circuit, repetitions=5)
        for _, value in result.measurements.items():
            assert value.shape == (5, 1)


@pytest.mark.parametrize("mode", ["noiseless", "noisy"])
def test_cirq_qsim_circuit_memoization_simulate_expectation_values_sweep(mode: str):
    execution_repetitions = 3
    qsim_sim = qsimcirq.QSimSimulator(circuit_memoization_size=4)
    cirq_sim = cirq.Simulator()

    a, b = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]

    x_exp = sympy.Symbol("x_exp")
    h_exp = sympy.Symbol("h_exp")
    circuit = cirq.Circuit(
        cirq.X(a) ** x_exp,
        cirq.H(b),
        cirq.H(a) ** h_exp,
        cirq.H(b) ** h_exp,
    )
    params = [
        {x_exp: 0, h_exp: 0},  # |0+)
        {x_exp: 1, h_exp: 0},  # |1+)
        {x_exp: 0, h_exp: 1},  # |+0)
        {x_exp: 1, h_exp: 1},  # |-0)
    ]
    psum1 = cirq.Z(a) + 3 * cirq.X(b)
    psum2 = cirq.X(a) - 3 * cirq.Z(b)

    if mode == "noisy":
        circuit.append(NoiseTrigger().on(a))

    cirq_result = cirq_sim.simulate_expectation_values_sweep(
        circuit, [psum1, psum2], params
    )

    for _ in range(execution_repetitions):
        qsim_result = qsim_sim.simulate_expectation_values_sweep(
            circuit, [psum1, psum2], params
        )
        assert cirq.approx_eq(qsim_result, cirq_result, atol=1e-5)


def test_qsimcirq_identity_expectation_value():
    objs = [(1.5, "II"), (-0.3, "IZ")]
    num_qubits = 2
    qubits = cirq.LineQubit.range(num_qubits)
    cirq_circuit = cirq.Circuit(cirq.H(qubits[0]), cirq.CNOT(qubits[0], qubits[1]))

    hamiltonian = 0
    for w, pauli in objs:
        pauli = pauli[::-1]
        hamiltonian += float(w) * cirq.PauliString(
            (
                cirq.I(cirq.LineQubit(i))
                if p == "I"
                else cirq.Z(cirq.LineQubit(i)) if p == "Z" else None
            )
            for i, p in enumerate(pauli)
        )

    qsimSim = qsimcirq.QSimSimulator()
    qsimcirq_result = qsimSim.simulate_expectation_values(cirq_circuit, hamiltonian)
    cirqSim = cirq.Simulator()
    cirq_result = cirqSim.simulate_expectation_values(cirq_circuit, hamiltonian)
    assert cirq.approx_eq(qsimcirq_result, cirq_result, atol=1e-6)


def test_cirq_global_phase_gate():
    qsim_sim = qsimcirq.QSimSimulator()
    cirq_sim = cirq.Simulator()

    a, b, c = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]

    circuit = cirq.Circuit(
        [
            cirq.Moment(
                [
                    cirq.H(a),
                    cirq.H(b),
                    cirq.H(c),
                    cirq.global_phase_operation(np.exp(0.4j * np.pi)),
                ]
            ),
            cirq.Moment(
                [
                    cirq.global_phase_operation(np.exp(0.7j * np.pi)).controlled_by(a),
                ]
            ),
        ]
    )

    cirq_result = cirq_sim.simulate(circuit)
    qsim_result = qsim_sim.simulate(circuit)

    assert cirq.approx_eq(
        qsim_result.state_vector(), cirq_result.state_vector(), atol=1e-6
    )


def test_1d_representation():
    qsim_sim = qsimcirq.QSimSimulator()
    qs = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.H.on_each(qs), cirq.X(qs[0]), cirq.Y(qs[1]))

    want = np.array([0.0 - 0.5j, 0.0 + 0.5j, 0.0 - 0.5j, 0.0 + 0.5j])
    _, res, _ = qsim_sim.simulate_into_1d_array(c)
    np.testing.assert_allclose(res, np.array(want, dtype=np.complex64))


def test_get_seed():
    # Test range and Python int type.
    qsim_sim = qsimcirq.QSimSimulator(seed=42)
    for _ in range(100):
        seed = qsim_sim.get_seed()
        assert isinstance(seed, int)
        assert 0 <= seed < 2**31 - 1

    # Test determinism for int, Generator, and RandomState seeds.
    sim1 = qsimcirq.QSimSimulator(seed=42)
    sim2 = qsimcirq.QSimSimulator(seed=42)
    sim_gen1 = qsimcirq.QSimSimulator(seed=np.random.default_rng(42))
    sim_gen2 = qsimcirq.QSimSimulator(seed=np.random.default_rng(42))
    assert sim1.get_seed() == sim2.get_seed()
    assert sim_gen1.get_seed() == sim_gen2.get_seed()

    sim_rs1 = qsimcirq.QSimSimulator(seed=np.random.RandomState(42))
    sim_rs2 = qsimcirq.QSimSimulator(seed=np.random.RandomState(42))
    assert sim_rs1.get_seed() == sim_rs2.get_seed()

    # Test default (None) seed.
    assert 0 <= qsimcirq.QSimSimulator().get_seed() < 2**31 - 1

    # Test subsequent calls.
    sim = qsimcirq.QSimSimulator(seed=42)
    seeds = {sim.get_seed() for _ in range(10)}
    assert len(seeds) > 1


def test_qsim_circuit_eq():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.H(q0))
    qsim_circuit = qsimcirq.QSimCircuit(circuit)
    qsim_circuit_2 = qsimcirq.QSimCircuit(circuit)

    # Test that identical QSimCircuits are equal.
    assert qsim_circuit == qsim_circuit_2
    assert qsim_circuit == qsim_circuit

    # Test that QSimCircuit and cirq.Circuit are not equal.
    assert qsim_circuit != circuit
    assert circuit != qsim_circuit

    # Test that QSimCircuit and other types are not equal. Note: the use of !=
    # instead of "is not None" is deliberate in order to test __eq__.
    class NotACircuit:
        pass

    for not_a_circuit in (
        None,
        "not a circuit",
        1,
        1.0,
        [],
        {},
        set(),
        (),
        NotACircuit(),
    ):
        # Test both a != b and b != a, to verify __eq__ is symmetric.
        assert qsim_circuit != not_a_circuit
        assert not_a_circuit != qsim_circuit

    # Different QSimCircuits are not equal.
    circuit_diff = cirq.Circuit(cirq.X(q0))
    qsim_circuit_diff = qsimcirq.QSimCircuit(circuit_diff)
    assert qsim_circuit != qsim_circuit_diff


def test_qsim_simulator_reserved_keys():
    for key in ("c", "i", "s"):
        with pytest.raises(
            ValueError,
            match=r'Keys \{"c", "i", "s"\} are reserved for internal use and cannot be '
            "used in QSimCircuit instantiation.",
        ):
            _ = qsimcirq.QSimSimulator(qsim_options={key: 1})
