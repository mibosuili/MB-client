# Copyright 2026 mibosuili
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

"""Shared pedagogical helpers for MB Client tutorial notebooks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import math
import os
import time

from dotenv import find_dotenv, load_dotenv
import numpy as np

from mb_client import (
    ExecutionResult,
    MBCloudClient,
    QuantumCircuit,
    ServerConnectionError,
    encode_circuit,
)
from mb_client.circuit import Gate
from mb_client.circuit.gates import UnitaryGate
from mb_client.circuit.operations import Measure
from mb_client.compilation import translate_basis

SIMULATOR_SUPPORTED_OPERATIONS = frozenset({
    "barrier",
    "cx",
    "cz",
    "delay",
    "h",
    "id",
    "measure",
    "rx",
    "ry",
    "rz",
    "x",
    "y",
})


def connect_mb_cloud(
    base_url: str | None = None,
    api_key: str | None = None,
    *,
    preferred_device: str | None = None,
    min_qubits: int = 1,
) -> tuple[MBCloudClient, str, tuple[int, ...]]:
    """Connect to MB Cloud and select an online resource with enough qubits.

    Searches upward from the current working directory for a ``.env`` file so
    notebooks launched from ``examples/tutorial/`` still discover a
    repository-root ``.env`` configuration.
    """
    dotenv_path = find_dotenv(usecwd=True)
    if dotenv_path:
        load_dotenv(dotenv_path, override=False)

    resolved_url = (
        base_url
        or os.getenv("MB_CLOUD_BASE_URL")
        or "https://cloud.mbslabs.tech"
    )
    resolved_key = api_key or os.getenv("MB_CLOUD_API_KEY")
    target_device = preferred_device or os.getenv("MB_CLOUD_DEVICE", "simulator-gpu")

    client = MBCloudClient(base_url=resolved_url, api_key=resolved_key)
    health = client.ping()
    resources = client.resources()

    selected = None
    selected_qubits: tuple[int, ...] = ()

    # Prefer the requested device when it is online and has sufficient qubits.
    ordered_resources = sorted(
        resources,
        key=lambda item: (item.get("id") != target_device, item.get("id", "")),
    )
    for resource in ordered_resources:
        if resource.get("status") != "online":
            continue
        available = _available_qubit_indices(resource)
        if len(available) >= min_qubits:
            selected = resource
            selected_qubits = tuple(available[:min_qubits])
            break

    if selected is None:
        summary = [
            f"{r.get('id')} ({r.get('status')})" for r in resources
        ] or ["none reported"]
        raise RuntimeError(
            f"No online resource with at least {min_qubits} available qubit(s). "
            f"Reported resources: {', '.join(summary)}"
        )

    device_id = str(selected["id"])
    print(f"Server   : {client.base_url} (health: {health})")
    print(f"Resource : {device_id} ({selected.get('name', device_id)})")
    print(f"Qubits   : {selected_qubits}")
    return client, device_id, selected_qubits


def _available_qubit_indices(resource: Mapping[str, object]) -> list[int]:
    indices: list[int] = []
    for entry in resource.get("qubits", ()):
        if not isinstance(entry, Mapping) or entry.get("status") != "available":
            continue
        raw_id = entry.get("id", entry.get("index"))
        if isinstance(raw_id, int):
            indices.append(raw_id)
        elif isinstance(raw_id, str):
            digits = raw_id[1:] if raw_id.startswith("q") else raw_id
            if digits.isdigit():
                indices.append(int(digits))
    return sorted(set(indices))


def assign_physical_qubits(
    programs: QuantumCircuit | Sequence[QuantumCircuit],
    physical_qubits: Sequence[int],
) -> list[QuantumCircuit]:
    """Return copies of ``programs`` mapped onto ``physical_qubits``."""
    batch = [programs] if isinstance(programs, QuantumCircuit) else list(programs)
    qubits = tuple(int(q) for q in physical_qubits)
    mapped: list[QuantumCircuit] = []
    for circuit in batch:
        if len(qubits) < circuit.num_qubits:
            raise ValueError(
                f"Circuit {circuit.name!r} requires {circuit.num_qubits} qubits, "
                f"but only {len(qubits)} physical qubits were supplied"
            )
        clone = copy.deepcopy(circuit)
        clone.physical_qubits = qubits[: clone.num_qubits]
        mapped.append(clone)
    return mapped


def unroll_to_simulator_gates(circuit: QuantumCircuit) -> QuantumCircuit:
    """Lower custom/unitary/half-pi gates into the simulator-supported gate set.

    Preserves native simulator instructions (such as ``h``, ``cx``, ``cz``,
    ``rx``, ``ry``, and ``rz``) without expanding them into ``sx`` or ``sy``,
    recursively inlines ``to_gate()`` subcircuit definitions, synthesizes
    single-qubit ``UnitaryGate`` matrices via Euler ``rz``-``ry``-``rz``
    rotations, and maps ``sx`` / ``sy`` to ``rx(pi/2)`` / ``ry(pi/2)``.
    """
    target = QuantumCircuit(circuit.num_qubits, circuit.num_clbits, name=circuit.name)
    target = target.with_bias(circuit.bias)
    target.metadata = copy.deepcopy(circuit.metadata)
    target.physical_qubits = tuple(circuit.physical_qubits)
    _unroll_into(target, circuit, tuple(range(circuit.num_qubits)), ())
    return target


def _wrap_angle(angle: float) -> float:
    wrapped = (float(angle) + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if math.isclose(wrapped, -math.pi, abs_tol=1e-10) else wrapped


def _unroll_into(
    target: QuantumCircuit,
    source: QuantumCircuit,
    parent_qargs: tuple[int, ...],
    stack: tuple[str, ...],
) -> None:
    for item in source.data:
        op = item.operation
        qargs = tuple(parent_qargs[q.index] for q in item.qubits)
        cargs = tuple(c.index for c in item.clbits)

        if op.name in SIMULATOR_SUPPORTED_OPERATIONS:
            target.append(op, qargs, cargs)
            continue
        if op.name == "sx":
            target.rx(math.pi / 2.0, qargs[0])
            continue
        if op.name == "sxdg":
            target.rx(-math.pi / 2.0, qargs[0])
            continue
        if op.name == "sy":
            target.ry(math.pi / 2.0, qargs[0])
            continue
        if op.name == "rxy":
            theta_val, phi_val = float(op.params[0]), float(op.params[1])
            target.rz(-phi_val, qargs[0])
            target.rx(theta_val, qargs[0])
            target.rz(phi_val, qargs[0])
            continue

        if op.name in stack:
            raise ValueError(f"Cyclic gate decomposition involving {op.name!r}")

        if isinstance(op, UnitaryGate):
            if op.num_qubits == 1:
                mat = op.matrix
                theta = 2.0 * math.atan2(abs(mat[1, 0]), abs(mat[0, 0]))
                if math.isclose(math.sin(theta / 2.0), 0.0, abs_tol=1e-10):
                    phi = 0.0
                    lam = float(np.angle(mat[1, 1]) - np.angle(mat[0, 0]))
                else:
                    phi = float(np.angle(mat[1, 0]) - np.angle(mat[0, 0]))
                    lam = float(np.angle(-mat[0, 1]) - np.angle(mat[0, 0]))
                for gate_fn, angle in (
                    (target.rz, lam),
                    (target.ry, theta),
                    (target.rz, phi),
                ):
                    canon = _wrap_angle(angle)
                    if not math.isclose(canon, 0.0, abs_tol=1e-10):
                        gate_fn(canon, qargs[0])
            else:
                lowered_2q = translate_basis(op)
                _unroll_into(target, lowered_2q, qargs, (*stack, op.name))
            continue

        if op.definition is not None:
            _unroll_into(target, op.definition, qargs, (*stack, op.name))
            continue

        raise ValueError(
            f"Operation {op.name!r} is not supported on the simulator and has no definition"
        )


MAX_CIRCUITS_PER_JOB = 100
MAX_OPERATIONS_PER_CIRCUIT = 10_000
MAX_SHOTS_PER_JOB = 1_000_000
MAX_PHYSICAL_QUBITS_PER_JOB = 64

_LAST_SUBMIT_TIME: float = 0.0


def _is_rate_limit_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(
        keyword in message
        for keyword in ("限速", "频率", "429", "too many", "rate limit", "throttl")
    )


def submit_batch(
    client: MBCloudClient,
    programs: QuantumCircuit | Sequence[QuantumCircuit],
    *,
    device: str,
    shots: int = 1024,
    timeout: float = 180.0,
    polling_interval: float = 2.0,
    min_submit_interval: float = 2.0,
    max_retries: int = 4,
    metadata: dict | None = None,
) -> ExecutionResult:
    """Validate platform quotas, pace requests, submit, and await a circuit batch."""
    global _LAST_SUBMIT_TIME

    batch = [programs] if isinstance(programs, QuantumCircuit) else list(programs)
    if not 1 <= len(batch) <= MAX_CIRCUITS_PER_JOB:
        raise ValueError(
            f"Batch size {len(batch)} is outside the MB Cloud per-job limit "
            f"(1..{MAX_CIRCUITS_PER_JOB} circuits)"
        )
    if not 1 <= shots <= MAX_SHOTS_PER_JOB:
        raise ValueError(
            f"shots={shots} is outside the MB Cloud limit (1..{MAX_SHOTS_PER_JOB})"
        )

    used_qubits: set[int] = set()
    is_simulator = "simulator" in device.lower()
    for idx, circuit in enumerate(batch):
        if len(circuit.data) > MAX_OPERATIONS_PER_CIRCUIT:
            raise ValueError(
                f"Circuit {idx} ({circuit.name!r}) has {len(circuit.data)} operations, "
                f"exceeding the {MAX_OPERATIONS_PER_CIRCUIT} limit"
            )
        used_qubits.update(circuit.physical_qubits)
        encode_circuit(circuit)
        if is_simulator:
            unsupported = sorted({
                inst.operation.name
                for inst in circuit.data
                if inst.operation.name not in SIMULATOR_SUPPORTED_OPERATIONS
            })
            if unsupported:
                raise ValueError(
                    f"Circuit {idx} ({circuit.name!r}) uses gate(s) {unsupported} "
                    f"not supported by simulator {device!r}; call unroll_to_simulator_gates() first"
                )

    if len(used_qubits) > MAX_PHYSICAL_QUBITS_PER_JOB:
        raise ValueError(
            f"Batch references {len(used_qubits)} physical qubits, "
            f"exceeding the {MAX_PHYSICAL_QUBITS_PER_JOB} limit"
        )

    # Pace consecutive submissions so iterative hybrid loops avoid HTTP 429 bursts.
    if min_submit_interval > 0.0 and _LAST_SUBMIT_TIME > 0.0:
        elapsed = time.monotonic() - _LAST_SUBMIT_TIME
        if elapsed < min_submit_interval:
            time.sleep(min_submit_interval - elapsed)

    job = None
    for attempt in range(max_retries + 1):
        try:
            job = client.run(
                batch,
                device=device,
                shots=shots,
                measure_level="state",
                metadata=metadata,
            )
            _LAST_SUBMIT_TIME = time.monotonic()
            break
        except ServerConnectionError as exc:
            if not _is_rate_limit_error(exc) or attempt == max_retries:
                raise
            delay = 4.0 * (2 ** attempt)
            print(f"Rate limit hit during submission ({exc}); retrying in {delay:.0f}s...")
            time.sleep(delay)

    assert job is not None
    print(
        f"Submitted {len(batch)} circuit(s) to {device!r} "
        f"(shots={shots}) | Job ID: {job.id}"
    )

    for attempt in range(max_retries + 1):
        try:
            return job.wait(timeout=timeout, polling_interval=polling_interval)
        except ServerConnectionError as exc:
            if not _is_rate_limit_error(exc) or attempt == max_retries:
                raise
            delay = 4.0 * (2 ** attempt)
            print(
                f"Rate limit hit while polling job {job.id} ({exc}); "
                f"resuming wait in {delay:.0f}s..."
            )
            time.sleep(delay)
    raise RuntimeError(f"Unreachable retry exit for job {job.id}")


def counts_to_probabilities(
    counts: Mapping[str, int],
    num_clbits: int | None = None,
) -> dict[str, float]:
    """Convert bitstring counts into normalized empirical probabilities."""
    total_shots = sum(counts.values())
    if total_shots <= 0:
        raise ValueError("counts dictionary must have a positive shot sum")

    if num_clbits is None:
        num_clbits = len(next(iter(counts)))

    probabilities = {
        format(index, f"0{num_clbits}b"): 0.0
        for index in range(1 << num_clbits)
    }
    for bitstring, count in counts.items():
        probabilities[bitstring] = count / total_shots
    return probabilities


def measure_in_pauli_basis(
    state_circuit: QuantumCircuit,
    pauli_map: Mapping[int, str],
    *,
    name_suffix: str | None = None,
) -> QuantumCircuit:
    """Append Pauli basis-rotation gates and ``measure_all()`` to a state circuit.

    Supported single-qubit Pauli labels are ``'I'``, ``'X'``, ``'Y'``, and ``'Z'``.
    """
    measured = copy.deepcopy(state_circuit)
    if name_suffix:
        measured.name = f"{state_circuit.name}_{name_suffix}"

    for qubit, axis in sorted(pauli_map.items()):
        label = axis.upper()
        if label in ("I", "Z"):
            continue
        if label == "X":
            measured.h(qubit)
        elif label == "Y":
            measured.rz(-math.pi / 2, qubit)
            measured.h(qubit)
        else:
            raise ValueError(f"Unsupported Pauli axis {axis!r}; expected I, X, Y, or Z")

    measured.measure_all()
    return measured


def pauli_expectation_from_counts(
    counts: Mapping[str, int],
    active_qubits: Sequence[int],
) -> tuple[float, float]:
    """Compute ``(<P>, std_error)`` from ``c[n-1]...c[0]`` bitstring counts.

    Assumes every qubit in ``active_qubits`` was rotated into its eigenbasis
    prior to computational-basis measurement into the matching classical bit.
    """
    total_shots = sum(counts.values())
    if total_shots <= 0:
        raise ValueError("counts must contain at least one shot")

    active = tuple(active_qubits)
    if not active:
        return 1.0, 0.0

    accum = 0.0
    for bitstring, count in counts.items():
        parity = sum(int(bitstring[-1 - q]) for q in active) & 1
        eigenvalue = -1.0 if parity else 1.0
        accum += eigenvalue * count

    mean = accum / total_shots
    variance = max(0.0, 1.0 - mean * mean)
    std_error = math.sqrt(variance / total_shots)
    return mean, std_error


# ---------------------------------------------------------------------------
# Local reference statevector utilities (for Section 4 theoretical baselines)
# ---------------------------------------------------------------------------

def ideal_statevector(circuit: QuantumCircuit) -> np.ndarray:
    """Evaluate the exact statevector of a bound unitary prefix of ``circuit``.

    Qubit ``0`` corresponds to the least-significant bit of the state index, so
    basis index ``k`` matches the ``q[n-1]...q[0]`` binary representation.
    """
    if circuit.parameters:
        unbound = sorted(p.name for p in circuit.parameters)
        raise ValueError(f"Bind parameters before ideal simulation: {unbound}")

    num_qubits = circuit.num_qubits
    state = np.zeros(1 << num_qubits, dtype=complex)
    state[0] = 1.0
    state = state.reshape((2,) * num_qubits)

    for inst in circuit.data:
        op = inst.operation
        if op.name in ("barrier", "delay", "id"):
            continue
        if isinstance(op, Measure) or op.name == "measure":
            continue
        if op.name == "reset":
            raise ValueError("ideal_statevector does not support mid-circuit reset")
        qargs = tuple(q.index for q in inst.qubits)
        state = _apply_gate_tensor(state, op, qargs, num_qubits)

    return state.ravel()


def ideal_probabilities(circuit: QuantumCircuit) -> dict[str, float]:
    """Compute exact measurement probabilities in ``c[m-1]...c[0]`` format."""
    sv = ideal_statevector(circuit)
    probs_full = np.abs(sv) ** 2
    num_qubits = circuit.num_qubits

    measurements = [
        (inst.qubits[0].index, inst.clbits[0].index)
        for inst in circuit.data
        if isinstance(inst.operation, Measure) or inst.operation.name == "measure"
    ]
    if not measurements:
        return {
            format(idx, f"0{num_qubits}b"): float(probs_full[idx])
            for idx in range(1 << num_qubits)
        }

    num_clbits = circuit.num_clbits
    out = {format(idx, f"0{num_clbits}b"): 0.0 for idx in range(1 << num_clbits)}
    for basis_idx, prob in enumerate(probs_full):
        if prob <= 0.0:
            continue
        cl_value = 0
        for q_idx, c_idx in measurements:
            bit = (basis_idx >> q_idx) & 1
            cl_value |= bit << c_idx
        key = format(cl_value, f"0{num_clbits}b")
        out[key] += float(prob)
    return out


def _apply_gate_tensor(
    state: np.ndarray,
    op: Gate,
    qargs: tuple[int, ...],
    num_qubits: int,
) -> np.ndarray:
    # Note: axis (num_qubits - 1 - q) corresponds to logical qubit q so that
    # flat index k has bit q at (k >> q) & 1.
    if not isinstance(op, UnitaryGate) and op.definition is not None:
        sub_state = state
        for sub_inst in op.definition.data:
            mapped_q = tuple(qargs[q.index] for q in sub_inst.qubits)
            if isinstance(sub_inst.operation, Gate):
                sub_state = _apply_gate_tensor(
                    sub_state, sub_inst.operation, mapped_q, num_qubits
                )
        return sub_state

    mat = _gate_matrix(op)
    k = len(qargs)
    axes = [num_qubits - 1 - q for q in qargs]
    mat_tensor = mat.reshape((2,) * (2 * k))
    contracted = np.tensordot(mat_tensor, state, axes=(list(range(k, 2 * k)), axes))
    # tensordot places the new output axes at positions 0..k-1; move them back.
    return np.moveaxis(contracted, list(range(k)), axes)


def _gate_matrix(op: Gate) -> np.ndarray:
    if isinstance(op, UnitaryGate):
        return op.matrix
    name = op.name
    if name == "x":
        return np.array([[0, 1], [1, 0]], dtype=complex)
    if name == "y":
        return np.array([[0, -1j], [1j, 0]], dtype=complex)
    if name == "h":
        return np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2.0)
    if name == "sx":
        return 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)
    if name == "sxdg":
        return 0.5 * np.array([[1 - 1j, 1 + 1j], [1 + 1j, 1 - 1j]], dtype=complex)
    if name == "sy":
        c = math.sqrt(0.5)
        return np.array([[c, -c], [c, c]], dtype=complex)
    if name == "rx":
        theta = float(op.params[0])
        c, s = math.cos(theta / 2), math.sin(theta / 2)
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    if name == "ry":
        theta = float(op.params[0])
        c, s = math.cos(theta / 2), math.sin(theta / 2)
        return np.array([[c, -s], [s, c]], dtype=complex)
    if name == "rz":
        phi = float(op.params[0])
        return np.diag([ np.exp(-0.5j * phi), np.exp(0.5j * phi) ])
    if name == "rxy":
        theta, phi = float(op.params[0]), float(op.params[1])
        c, s = math.cos(theta / 2), math.sin(theta / 2)
        return np.array(
            [
                [c, -1j * np.exp(-1j * phi) * s],
                [-1j * np.exp(1j * phi) * s, c],
            ],
            dtype=complex,
        )
    if name == "cx":
        # Control is qargs[0] (axis 0 of 2-qubit operator -> MSB of 4x4 matrix).
        return np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
            dtype=complex,
        )
    if name == "cz":
        return np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)
    raise ValueError(f"Unsupported gate in ideal simulator: {name!r}")


def statevector_to_bloch(state: np.ndarray) -> tuple[float, float, float]:
    """Convert a normalized 1-qubit statevector [alpha, beta] to Bloch (rx, ry, rz)."""
    vec = np.asarray(state, dtype=complex).ravel()
    if vec.shape != (2,):
        raise ValueError("statevector_to_bloch expects a 2-element statevector")
    alpha, beta = vec[0], vec[1]
    coherence = np.conj(alpha) * beta
    rx = float(2.0 * np.real(coherence))
    ry = float(2.0 * np.imag(coherence))
    rz = float(np.abs(alpha) ** 2 - np.abs(beta) ** 2)
    return rx, ry, rz


def draw_bloch_sphere(
    ax,
    *,
    title: str | None = None,
    elev: float = 22.0,
    azim: float = 38.0,
) -> None:
    """Render a clean wireframe/shaded 3D unit Bloch sphere on a Matplotlib 3D Axes."""
    u = np.linspace(0.0, 2.0 * math.pi, 60)
    v = np.linspace(0.0, math.pi, 36)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))

    ax.plot_surface(xs, ys, zs, color="#e0f2fe", alpha=0.14, linewidth=0, shade=False)
    ax.plot_wireframe(xs, ys, zs, rstride=6, cstride=6, color="#94a3b8", alpha=0.22, linewidth=0.5)

    # Equatorial (XY) and meridian (XZ, YZ) reference circles
    ring = np.linspace(0.0, 2.0 * math.pi, 180)
    zeros = np.zeros_like(ring)
    ax.plot(np.cos(ring), np.sin(ring), zeros, color="#64748b", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.plot(np.cos(ring), zeros, np.sin(ring), color="#94a3b8", linestyle=":", linewidth=0.7, alpha=0.5)
    ax.plot(zeros, np.cos(ring), np.sin(ring), color="#94a3b8", linestyle=":", linewidth=0.7, alpha=0.5)

    # Coordinate axes through the origin
    span = 1.15
    ax.plot([-span, span], [0, 0], [0, 0], color="#475569", linewidth=0.9, alpha=0.75)
    ax.plot([0, 0], [-span, span], [0, 0], color="#475569", linewidth=0.9, alpha=0.75)
    ax.plot([0, 0], [0, 0], [-span, span], color="#475569", linewidth=0.9, alpha=0.75)

    ax.text(1.26, 0.0, 0.0, "+x (|+⟩)", fontsize=8.5, ha="center", va="center", color="#334155")
    ax.text(0.0, 1.26, 0.0, "+y (|+i⟩)", fontsize=8.5, ha="center", va="center", color="#334155")
    ax.text(0.0, 0.0, 1.26, "|0⟩ (+z)", fontsize=9, fontweight="bold", ha="center", va="center", color="#0f172a")
    ax.text(0.0, 0.0, -1.28, "|1⟩ (-z)", fontsize=9, fontweight="bold", ha="center", va="center", color="#0f172a")

    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_zlim(-1.25, 1.25)
    ax.set_box_aspect((1.0, 1.0, 1.0))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    if title:
        ax.set_title(title, pad=8, fontsize=10.5)
