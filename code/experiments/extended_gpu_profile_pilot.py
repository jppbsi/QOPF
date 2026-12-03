"""Run a bounded prefix of the ten-million-point classical OPF GPU prototype."""
import argparse,csv,hashlib,json
from pathlib import Path
from .gpu_profile_feasibility import gpu_run
from .opf_profile import make_dataset

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--n',type=int,default=10000000);p.add_argument('--sources',type=int,default=16384);p.add_argument('--family',default='overlapping');p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 if args.output.exists():p.error('Choose a fresh output directory')
 args.output.mkdir(parents=True)
 x,y,roots=make_dataset(args.n,args.family,0);arrays,trace,stats=gpu_run(x,y,roots,args.sources)
 stats.update(family=args.family,data_seed=0,prototypes=roots.tolist(),complete_training=len(trace)==args.n,measured_source_fraction=len(trace)/args.n,quantum_circuits_executed=False)
 stats['array_sha256']={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in arrays.items()}
 stats['source_sha256']={f:hashlib.sha256(Path('experiments',f).read_bytes()).hexdigest() for f in ['gpu_profile_feasibility.py','opf_gpu_queue.cpp','extended_gpu_profile_pilot.py']}
 (args.output/'measurement.json').write_text(json.dumps(stats,indent=2))
 with (args.output/'steps.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['step','source','improvements']);w.writerows((i,s,k) for i,(s,k) in enumerate(trace))
 print(json.dumps(stats,indent=2),flush=True)
if __name__=='__main__':main()
