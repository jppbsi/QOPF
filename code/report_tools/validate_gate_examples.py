"""Check the report's four-bit arithmetic and constant comparisons."""
from qopf.reversible import ReversibleCircuit, constant_less_register
from qopf.feature_arithmetic import add_constant


def verify():
    increment = ReversibleCircuit(4)
    add_constant(increment, tuple(range(4)), 1)
    word = 7
    trace = [format(word, '04b')]
    for gate in increment.gates:
        if all((word >> q) & 1 for q in gate.controls):
            word ^= 1 << gate.target
        trace.append(format(word, '04b'))
    assert trace == ['0111','1111','1011','1001','1000']
    for value in range(16):
        assert next(iter(increment.apply({value: 1}))) == (value+1) % 16
    for constant in (0, 5, 9):
        circuit = ReversibleCircuit(5)
        constant_less_register(circuit, constant, tuple(range(4)), 4)
        for value in range(16):
            result = next(iter(circuit.apply({value: 1})))
            assert result & 15 == value
            assert (result >> 4) == int(constant < value)
            assert next(iter(circuit.inverse().apply({result: 1}))) == value
    for x in range(4):
        low, high = x & 1, x >> 1
        values = [0]
        for term in (9, -5*low, 4*low*high, -8*high):
            values.append((values[-1]+term) % 16)
        assert values[-1] == (x-3)**2
    return {'increment_trace': trace, 'all_16_increments_checked': True,
            'constant_comparisons_checked': [0, 5, 9], 'four_distance_block_results_checked': True}


if __name__ == '__main__':
    import json
    print(json.dumps(verify(), indent=2))
