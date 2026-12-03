"""Execute a project notebook using this Python environment, without registering a kernel.

Example: python -m experiments.execute_notebook --results results/wine_notebook_v1
Requires the optional notebooks dependencies. Existing result directories are rejected.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile


def main():
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager

    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook',type=Path,default=root/'notebooks/qopf_coordinate.ipynb')
    parser.add_argument('--results',type=Path,required=True)
    args=parser.parse_args()
    results=args.results.resolve()
    if results.exists():parser.error('Choose a new results directory')
    notebook=args.notebook.resolve()
    nb=nbformat.read(notebook,as_version=4)
    # A temporary kernelspec binds execution to sys.executable, not another Jupyter Python.
    with tempfile.TemporaryDirectory(prefix='qopf_notebook_') as temp:
        kernels=Path(temp)/'kernels';spec=kernels/'qopf';spec.mkdir(parents=True)
        (spec/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
                                                  'display_name':'QOPF execution','language':'python'}))
        manager=KernelManager(kernel_name='qopf',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernels)]))
        client=NotebookClient(nb,km=manager,timeout=1800,resources={'metadata':{'path':str(root)}})
        env={**os.environ,'QOPF_NOTEBOOK_OUTPUT':str(results),'IPYTHONDIR':str(Path(temp)/'ipython'),
             'JUPYTER_RUNTIME_DIR':str(Path(temp)/'runtime'),'MPLCONFIGDIR':str(Path(temp)/'matplotlib')}
        try:
            client.execute(env=env)
        finally:
            # Preserve cell outputs, including an error traceback if execution fails.
            nbformat.write(nb,notebook)
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
    print(f'Executed notebook: {notebook}')
    print(f'Results: {results}')


if __name__=='__main__':main()
