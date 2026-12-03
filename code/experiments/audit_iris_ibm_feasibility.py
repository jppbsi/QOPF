"""Compilação local da QROM do Iris e estimativa de duração, sem jobs IBM.

FakeTorino fornece um snapshot histórico, não a calibração atual de uma QPU.
O circuito corresponde a uma tentativa com uma iteração de Grover.
"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np
from qiskit import ClassicalRegister, QuantumRegister, QuantumCircuit, qpy, transpile
from qiskit.transpiler.passes.synthesis import HLSConfig
from qiskit_ibm_runtime.fake_provider import FakeTorino

from experiments.opf_profile import profile_opf
from qopf.reversible import ReversibleCircuit, load_words

ROOT = Path(__file__).resolve().parents[1]


def make_concrete_circuit(directory,inline_qrom=False):
    config = json.loads((directory/'summary.json').read_text())
    rows = [line.split(',') for line in (directory/'bezdekIris.data').read_text().splitlines() if line.strip()]
    x = np.rint(np.array([r[:4] for r in rows],float)*10).astype(np.int64)
    label_names = sorted({r[4] for r in rows})
    y = np.array([label_names.index(r[4]) for r in rows])
    prototypes = config['iris_serial_qrom_initial_snapshot']['prototypes']
    coordinate_bits = config['registers']['features']//x.shape[1]
    value_bits = config['registers']['current_cost']
    address_bits = config['registers']['index']
    infinity = (1 << value_bits)-1
    records=[]
    for node,point in enumerate(x):
        word = sum(int(v) << (j*coordinate_bits) for j,v in enumerate(point))
        word |= (0 if node in prototypes else infinity) << (x.shape[1]*coordinate_bits)
        word |= 1 << (x.shape[1]*coordinate_bits+value_bits)
        records.append(word)
    payload_bits = config['qram']['data_bits_per_record']
    serial = ReversibleCircuit(address_bits+payload_bits, name='packed_iris_QROM')
    load_words(serial,tuple(range(address_bits)),records,tuple(range(address_bits,address_bits+payload_bits)))
    read = serial.to_qiskit().to_gate()
    with (directory/'iris_ideal_qram.qpy').open('rb') as stream:
        ideal = qpy.load(stream)[0]
    concrete = QuantumCircuit(*ideal.qregs,ClassicalRegister(address_bits,'read_index'),name='iris_QROM_one_Grover_iteration')
    for entry in ideal.data:
        if entry.operation.name=='QRAM_IDEAL_XOR_READ' and inline_qrom:
            concrete.compose(read.definition,qubits=entry.qubits,inplace=True)
        else:
            concrete.append(read if entry.operation.name=='QRAM_IDEAL_XOR_READ' else entry.operation,entry.qubits,entry.clbits)
    concrete.measure(ideal.qregs[0],concrete.cregs[0])
    return concrete,x,y,prototypes


def native_statistics(circuit,backend):
    finishes = np.zeros(circuit.num_qubits)
    twoq=0; active=set(); errors=[]; oneq=0
    for entry in circuit.data:
        addresses=tuple(circuit.find_bit(q).index for q in entry.qubits)
        name=entry.operation.name
        if name=='barrier':
            finishes[list(addresses)]=max(finishes[list(addresses)])
            continue
        assert backend.target.instruction_supported(name,qargs=addresses),(name,addresses)
        prop=backend.target[name][addresses]
        assert prop is not None and prop.duration is not None,(name,addresses)
        ready=max(finishes[list(addresses)]) if addresses else 0
        finishes[list(addresses)]=ready+prop.duration
        active.update(addresses)
        if len(addresses)==2:
            twoq+=1
            if prop.error is not None:errors.append(prop.error)
        elif len(addresses)==1 and name not in ('measure','reset'):
            oneq+=1
    return {
        'target_register_width':circuit.num_qubits,'active_physical_qubits':len(active),
        'native_operations':{str(k):int(v) for k,v in circuit.count_ops().items()},
        'native_two_qubit_gates':twoq,'native_single_qubit_gates':oneq,
        'depth':circuit.depth(),'two_qubit_depth':circuit.depth(lambda e:len(e.qubits)==2),
        'asap_duration_seconds_from_target':float(max(finishes)),
        'qiskit_estimate_duration_seconds':float(circuit.estimate_duration(backend.target)),
        'sum_two_qubit_gate_error_rates':float(sum(errors)),
        'error_note':'sum of calibrated RB error estimates: diagnostic, not output infidelity or success probability',
        'isa_validated':True,
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'results/iris_qram_resources_v1')
    parser.add_argument('--output',type=Path,default=ROOT/'results/iris_ibm_feasibility_v1')
    parser.add_argument('--optimization-level',type=int,default=1)
    parser.add_argument('--mcx-clean-ancillas',type=int,default=0)
    parser.add_argument('--inline-qrom',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    concrete,x,y,prototypes=make_concrete_circuit(args.input,args.inline_qrom)
    if args.mcx_clean_ancillas:
        concrete.add_register(QuantumRegister(args.mcx_clean_ancillas,'mcx_work'))
    profile=profile_opf(x,y,prototypes)
    (args.output/'classical_profile.json').write_text(json.dumps(profile.summary,indent=2)+'\n')
    with (args.output/'steps.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(profile.steps[0]));writer.writeheader();writer.writerows(profile.steps)
    print(json.dumps({'stage':'profile','n':len(x),'updates':profile.summary['total_improvements'],
                      'rounds':profile.summary['sources_processed'],'query_proxy':profile.summary['query_proxy']},ensure_ascii=False),flush=True)
    backend=FakeTorino()
    props=backend.properties()
    calibration={
        'backend':'FakeTorino','snapshot':props.last_update_date.isoformat(),
        'qubits':backend.num_qubits,
        'median_T1_seconds':float(np.median([props.t1(i) for i in range(backend.num_qubits)])),
        'median_T2_seconds':float(np.median([props.t2(i) for i in range(backend.num_qubits)])),
        'median_CZ_duration_seconds':float(np.median([p.duration for p in backend.target['cz'].values()])),
        'median_CZ_error':float(np.median([p.error for p in backend.target['cz'].values()])),
        'default_rep_delay_seconds':float(backend.default_rep_delay),
    }
    print(json.dumps({'stage':'compiling','input_qubits':concrete.num_qubits,'calibration':calibration}),flush=True)
    started=time.perf_counter()
    options={}
    if args.mcx_clean_ancillas:
        options['hls_config']=HLSConfig(mcx=['n_clean_m15'])
    native=transpile(concrete,backend=backend,optimization_level=args.optimization_level,seed_transpiler=0,**options)
    elapsed=time.perf_counter()-started
    stats=native_statistics(native,backend)
    result={
        'mode':'OFFLINE transpilation; no QPU jobs; no noisy simulation',
        'circuit':'Iris initial snapshot, source 0, one Grover iteration then measure index',
        'input_qubits':concrete.num_qubits,'calibration':calibration,
        'optimization_level':args.optimization_level,'seed_transpiler':0,
        'dedicated_clean_mcx_ancillas':args.mcx_clean_ancillas,
        'mcx_synthesis':'n_clean_m15' if args.mcx_clean_ancillas else 'default',
        'inline_qrom':args.inline_qrom,
        'transpile_wall_seconds':elapsed,**stats,
        'classical_rounds':profile.summary['sources_processed'],
        'classical_updates':profile.summary['total_improvements'],
        'ideal_successful_index_measurements_needed':profile.summary['total_improvements'],
        'query_proxy_not_exact_call_count':profile.summary['query_proxy'],
        'zero_improvement_rounds':profile.summary['zero_improvement_steps'],
        'runtime_note':'one compiled circuit duration does not predict complete adaptive training, queue wait, or mitigation overhead',
    }
    examples=[]
    for shots in (1,100,1000):
        examples.append({'shots':shots,'estimated_one_subjob_seconds':2+shots*(stats['qiskit_estimate_duration_seconds']+backend.default_rep_delay),
                         'includes':'2 s illustrative subjob overhead + duration + rep_delay; excludes queue and additional initialization/mitigation'})
    result['usage_examples']=examples
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    with (args.output/'iris_qrom_fake_torino.qpy').open('wb') as stream:qpy.dump(native,stream)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
