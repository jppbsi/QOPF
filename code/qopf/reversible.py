"""Reversible X/MCX, comparison and raw-feature loading primitives.

The distance program is built in feature_arithmetic. No marked-target table
is an input to these operations. A sparse gate simulator applies basis
permutations and phase flips to the joint registers.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Gate:
    kind: str
    target: int
    controls: tuple[int,...]=()


class ReversibleCircuit:
    """X, multi-controlled X and multi-controlled Z; each gate is self-inverse."""
    def __init__(self,num_qubits,gates=(),name="circuit"):
        self.num_qubits=num_qubits
        self.gates=list(gates)
        self.name=name

    def x(self,target,controls=()):
        self.gates.append(Gate("x",target,tuple(controls)))

    def phase(self,qubits):
        qubits=tuple(qubits)
        if not qubits: raise ValueError("A phase condition needs at least one qubit")
        self.gates.append(Gate("z",qubits[-1],qubits[:-1]))

    def inverse(self):
        return ReversibleCircuit(self.num_qubits,reversed(self.gates),self.name+"_inverse")

    def extend(self,other):
        if self.num_qubits!=other.num_qubits: raise ValueError("Register size mismatch")
        self.gates.extend(other.gates)

    def apply(self,state):
        """Execute gates on a sparse joint state, not on a precomputed g(t)."""
        result=dict(state)
        for gate in self.gates:
            control_mask=sum(1<<q for q in gate.controls)
            target_mask=1<<gate.target
            if gate.kind=="x":
                result={basis^target_mask if basis&control_mask==control_mask else basis:amplitude
                        for basis,amplitude in result.items()}
            else:
                mask=control_mask|target_mask
                result={basis:-amplitude if basis&mask==mask else amplitude
                        for basis,amplitude in result.items()}
        return result

    def to_qiskit(self):
        """Return an actual gate circuit; optional Qiskit dependency, no DiagonalGate."""
        try:
            from qiskit import QuantumCircuit
        except ImportError as exc:
            raise ImportError("Install the optional circuits extra: pip install '.[circuits]'") from exc
        circuit=QuantumCircuit(self.num_qubits,name=self.name)
        for gate in self.gates:
            if gate.kind=="z":
                if not gate.controls:
                    circuit.z(gate.target)
                else:
                    circuit.h(gate.target)
                    circuit.mcx(list(gate.controls),gate.target)
                    circuit.h(gate.target)
            elif gate.controls:
                circuit.mcx(list(gate.controls),gate.target)
            else:
                circuit.x(gate.target)
        return circuit

    def as_dict(self):
        return dict(name=self.name,num_qubits=self.num_qubits,
                    logical_gate_count=len(self.gates),
                    gates=[dict(kind=g.kind,target=g.target,controls=list(g.controls)) for g in self.gates])


def load_words(circuit,index,words,targets):
    """QROM XOR load of raw input words; no OPF predicate is evaluated here."""
    for address,word in enumerate(words):
        bits=[q for bit,q in enumerate(index) if not (address>>bit)&1]
        for q in bits: circuit.x(q)
        for bit,target in enumerate(targets):
            if (int(word)>>bit)&1: circuit.x(target,index)
        for q in reversed(bits): circuit.x(q)


def constant_less_register(circuit,constant,right,flag):
    """flag XOR= [constant < right], lexicographically, without a truth table."""
    for i in range(len(right)):
        if (constant>>i)&1: continue
        negative=[right[j] for j in range(i+1,len(right)) if not (constant>>j)&1]
        for q in negative: circuit.x(q)
        circuit.x(flag,[right[i],*right[i+1:]])
        for q in reversed(negative): circuit.x(q)


def register_less_register(circuit,left,right,flag,equal_work):
    """flag XOR= [left < right], using disjoint first-differing-bit clauses."""
    equality=ReversibleCircuit(circuit.num_qubits,name="equal_bits")
    for a,b,e in zip(left,right,equal_work):
        equality.x(e)
        equality.x(e,[a])
        equality.x(e,[b])
    circuit.extend(equality)
    for i in range(len(left)):
        circuit.x(left[i])
        circuit.x(flag,[left[i],right[i],*equal_work[i+1:]])
        circuit.x(left[i])
    circuit.extend(equality.inverse())


