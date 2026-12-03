"""Explicit reversible feature-distance gates for small Qiskit checks."""
from qiskit import QuantumCircuit
from qopf.reversible import ReversibleCircuit

def add_constant(circuit, target, value, controls=()):
    """Soma controlada módulo 2^m, sem qubits auxiliares adicionais.

    Para cada bit de value, um incremento propaga os carries do bit mais
    alto para o mais baixo, antes de mudar o bit inicial do incremento.
    """
    value %= 1 << len(target)
    for start in range(len(target)):
        if not (value >> start) & 1:
            continue
        for end in range(len(target) - 1, start, -1):
            circuit.x(target[end], [*controls, *target[start:end]])
        circuit.x(target[start], controls)


def distance_circuit(width, features, distance, source):
    """Acumula sum_j (x_j-a_j)^2 por somas modulares reversíveis.

    Usa x^2=sum_i 2^(2i)x_i + sum_(i<j)2^(i+j+1)x_ix_j.
    O resultado final é exato para os dados dentro do limite escolhido.
    """
    circuit = ReversibleCircuit(width, name="squared_euclidean_distance")
    add_constant(circuit, distance, sum(int(a)**2 for a in source))
    for word, a in zip(features, source):
        for i, bit in enumerate(word):
            add_constant(circuit, distance, (1 << (2*i)) - 2*int(a)*(1 << i), [bit])
            for j in range(i+1, len(word)):
                add_constant(circuit, distance, 1 << (i+j+1), [bit, word[j]])
    return circuit


def apply_basis(circuit, value):
    for gate in circuit.gates:
        mask = sum(1 << q for q in gate.controls)
        if value & mask == mask:
            if gate.kind == "x":
                value ^= 1 << gate.target
            elif value & (1 << gate.target):
                raise AssertionError("This validator expects only reversible arithmetic")
    return value


def encode_features(point, feature_registers):
    return sum(((int(v) >> bit) & 1) << q
               for v, word in zip(point, feature_registers)
               for bit, q in enumerate(word))


def extract_word(basis, word):
    return sum(((basis >> q) & 1) << bit for bit, q in enumerate(word))


