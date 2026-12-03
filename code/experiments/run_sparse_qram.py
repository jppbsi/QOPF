"""Run the two distance modes using a sparse, joint-register ideal QRAM.

Examples:
  python -m experiments.run_sparse_qram --dataset iris 
  python -m experiments.run_sparse_qram --dataset four 
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import resource

import numpy as np

from experiments.opf_profile import profile_opf
from qopf.grover import SearchConfig
from qopf.sparse_qram import SparseQRAMQOPF, IdealMemory, SparseQRAMKernel

ROOT=Path(__file__).resolve().parents[1]


def get_dataset(name,iris_path):
    if name=='iris':
        rows=[line.split(',') for line in iris_path.read_text().splitlines() if line.strip()]
        original=np.array([r[:4] for r in rows],dtype=float)
        points=np.rint(original*10).astype(np.int64)
        if points.shape!=(150,4) or not np.allclose(points/10,original):raise ValueError('Unexpected Iris precision or shape')
        labels=np.array([r[4] for r in rows])
        roots=[int(np.flatnonzero(labels==c)[0]) for c in np.unique(labels)]
        return points,labels,roots,{'file':str(iris_path),'sha256':hashlib.sha256(iris_path.read_bytes()).hexdigest(),
                                  'source':'https://archive.ics.uci.edu/dataset/53/iris','encoding':'coordinates multiplied by 10; no quantization of distances'}
    if name=='four':return np.array([[0],[1],[2],[3]]),np.array([0,0,1,1]),[0,3],{}
    if name=='eight':return np.array([[0,0],[0,1],[1,0],[1,1],[2,2],[2,3],[3,2],[3,3]]),np.array([0]*4+[1]*4),[0,7],{}
    x=np.array([(a,b) for a in range(4) for b in range(4)])
    return x,(x.sum(1)>3).astype(int),[0,15],{}


def validate(model,points,truth,roots):
    classes,codes=np.unique(truth,return_inverse=True)
    reference=profile_opf(points,codes,roots)
    np.testing.assert_array_equal(model.costs_,reference.costs)
    np.testing.assert_array_equal(model.predecessors_,reference.predecessors)
    np.testing.assert_array_equal(model.labels_,classes[reference.labels])
    np.testing.assert_array_equal(model.update_counts_,reference.update_counts)
    assert model.processing_order_.tolist()==[int(r['source']) for r in reference.steps]
    # Check the complete target list of each round independently, after fit.
    costs=np.full(len(points),np.inf);costs[roots]=0.
    for step in model.trace_:
        source=step['source'];cs=costs[source]
        delta=points-points[source]
        candidate=np.maximum(cs,np.sum(delta*delta,axis=1))
        targets=np.flatnonzero(candidate<costs).tolist()
        assert targets==step['updated'],(source,targets,step['updated'])
        costs[targets]=candidate[targets]
    return {'final_costs':True,'predecessors':True,'labels':True,'update_counts':True,
            'processing_order':True,'every_round_target_list':True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['iris','four','eight','grid16'],default='iris')
    parser.add_argument('--iris-path',type=Path,default=ROOT/'results/iris_qram_resources_v1/bezdekIris.data')
    parser.add_argument('--seeds',type=int,nargs='+',default=[0])
    parser.add_argument('--failure-probability',type=float,default=1e-3)
    parser.add_argument('--export-qiskit',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):parser.error('Choose a new, empty output directory')
    args.output.mkdir(parents=True,exist_ok=True)
    x,y,roots,dataset_meta=get_dataset(args.dataset,args.iris_path)
    results=[]
    for seed in args.seeds:
        model=SparseQRAMQOPF(
                             search=SearchConfig(seed=seed,failure_probability=args.failure_probability)).fit(x,y,prototypes=roots)
        validation=validate(model,x,y,roots)
        stats={**model.statistics_,'seed':seed,'validation':validation}
        model.save(args.output/f'seed{seed}_model.npz')
        (args.output/f'seed{seed}_trace.json').write_text(json.dumps(model.trace_,indent=2)+'\n')
        (args.output/f'seed{seed}_summary.json').write_text(json.dumps(stats,indent=2)+'\n')
        loaded=SparseQRAMQOPF.load(args.output/f'seed{seed}_model.npz')
        np.testing.assert_array_equal(loaded.predict(x),model.predict(x))
        results.append(stats)
        print(json.dumps({'seed':seed,'n':len(x),'logical_qubits':stats['logical_qubits'],
                          'stored_basis_slots':stats['stored_basis_slots'],'seconds':stats['training_simulation_seconds'],
                          'updates':stats['total_improvements'],'phase_calls':stats['phase_oracle_calls'],
                          'qram_reads':stats['qram_read_calls'],'validation':validation}),flush=True)
        if args.export_qiskit and seed==args.seeds[0]:
            from qiskit import qpy
            costs=np.full(len(x),(1 << model.value_bits_)-1,dtype=np.int64);costs[roots]=0
            memory=IdealMemory(model.layout_,costs,points=x)
            kernel=SparseQRAMKernel(memory,roots[0])
            with (args.output/'initial_attempt_ideal_qram.qpy').open('wb') as stream:qpy.dump(kernel.to_qiskit(),stream)
            basis=kernel.indices.copy();memory.read(basis,roots[0]);r=model.layout_
            with (args.output/'initial_coherent_read.csv').open('w') as stream:
                writer=csv.writer(stream)
                writer.writerow(['index','valid','encoded_cost','joint_basis_binary','amplitude_real'])
                for t,state in enumerate(basis):
                    writer.writerow([t,int((int(state)>>r.valid)&1),int(r.word(np.array([state],dtype=r.dtype),r.cost)[0]),
                                     format(int(state),f'0{r.num_qubits}b'),1/np.sqrt(kernel.space)])
    sources=['qopf/sparse_qram.py','qopf/feature_arithmetic.py','qopf/grover.py',str(Path(__file__).relative_to(ROOT))]
    metadata={'dataset':args.dataset,'seeds':args.seeds,'prototypes':roots,
              'python':platform.python_version(),'numpy':np.__version__,'input':dataset_meta,
              'source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
              'process_peak_rss_bytes_linux':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
              'hardware_qram':False,'gpu_used':False,'noisy_simulation':False}
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (args.output/'runs.json').write_text(json.dumps(results,indent=2)+'\n')
    fields=['seed','n','logical_qubits','stored_basis_slots','value_bits','total_improvements','phase_oracle_calls','qram_read_calls','weight_precompute_seconds','training_simulation_seconds']
    with (args.output/'runs.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(results)
    first=results[0]
    compact=first['compact_basis_and_amplitudes_bytes']
    memory_note=(f'Arranjos compactos: {compact:,} bytes; ' if compact is not None else 'Rótulos em inteiros Python, com armazenamento variável; ')
    lines=['# QOPF com QRAM ideal e representação esparsa','',
           f"Dataset: {args.dataset}; sementes: {args.seeds}; protótipos: {roots}.",'',
           f"O modelo tem {first['logical_qubits']} qubits, com {first['stored_basis_slots']} componentes de base armazenados. "
           'Essa representação não reduz o número de qubits do modelo: evita alocar amplitudes para combinações que a execução não ocupa.','',
           'A leitura de QRAM é aplicada como uma permutação XOR dos rótulos binários de base, mantendo as amplitudes. '
           'As comparações alteram reversivelmente bits auxiliares; a fase depende desses bits. Não preparamos uma tabela de melhorias. '
           'Em cada chamada, desfazemos a comparação, o cálculo da distância quando presente e a leitura, verificando o retorno dos auxiliares a zero.','',
           'As distâncias são calculadas com portas reversíveis a partir das coordenadas; a leitura de QRAM é ideal.','',
           '| Semente | Atualizações | Consultas de fase | Leituras QRAM | Simulação da conquista |',
           '|---|---:|---:|---:|---:|']
    for r in results:lines.append(f"| {r['seed']} | {r['total_improvements']} | {r['phase_oracle_calls']} | {r['qram_read_calls']} | {r['training_simulation_seconds']:.3f} s |")
    lines+=['',f"Vetor denso evitado: {first['dense_statevector_bytes_avoided']:,} bytes. "
            + memory_note
            + 'isso não inclui arrays temporários, objetos Python nem memória de entrada. '
            'Nenhuma tabela de distâncias de treino é armazenada.','',
            'Custos, predecessores, rótulos, contagens de atualização, ordem de processamento e lista de alvos de cada rodada '
            'foram conferidos com a referência clássica após o treinamento. A persistência foi conferida por save/load e predição.','',
            'Os tempos são da simulação clássica especializada em CPU, não de uma QPU nem de uma QRAM física. '
            'As consultas QRAM são abstratas; cada uma exige trabalho clássico em todos os componentes armazenados no simulador. '
            'O arquivo Qiskit, quando solicitado, é uma especificação com leituras opacas e não é diretamente executável em hardware.']
    (args.output/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
