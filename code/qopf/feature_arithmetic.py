"""Reversible squared distance; input coordinates, never a distance table."""
from .reversible import ReversibleCircuit


def add_constant(circuit, target, value, controls=()):
    """Controlled modular addition without extra work qubits."""
    value %= 1 << len(target)
    for start in range(len(target)):
        if (value >> start) & 1:
            for end in range(len(target)-1, start, -1):
                circuit.x(target[end], [*controls, *target[start:end]])
            circuit.x(target[start], controls)


def squared_distance(num_qubits, features, target, source):
    """Build |x,z> -> |x,z + sum_j(x_j-source_j)**2 mod 2**p>.

    features is a sequence of little-endian coordinate-qubit tuples; target
    is the p-qubit accumulator. source contains classical integer coordinates
    of the current conqueror, not a precomputed row of distances.

    Expand x**2 into single-bit and two-bit products and implement each term
    by controlled modular addition. Negative coefficients are reduced modulo
    2**p. Intermediate wrapping is harmless when the final true distance fits
    the accumulator; the caller enforces that bound. Reversing the returned
    X/MCX gate list subtracts the distance and clears an initially zero target.
    No arithmetic work qubits beyond the supplied registers are introduced.
    MCX is one high-level operation here, not one native two-qubit gate.
    """
    circuit = ReversibleCircuit(num_qubits, name="squared_distance")
    add_constant(circuit, target, sum(int(a)**2 for a in source))
    for word, a in zip(features, source):
        for i, bit in enumerate(word):
            add_constant(circuit, target, (1 << (2*i))-2*int(a)*(1 << i), [bit])
            for j in range(i+1, len(word)):
                add_constant(circuit, target, 1 << (i+j+1), [bit, word[j]])
    return circuit
