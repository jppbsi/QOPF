"""Plot full expected BBHT phase calls and recorded updates."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
rows=list(csv.DictReader((ROOT/'results/scaling_to_1000000/aggregate.csv').open()))
rows=[r for r in rows if r['policy']=='integer' and float(r['growth'])==8/7]

def output_path(name):
    folder='portugues' if Path(name).stem.endswith('_pt') else 'english'
    path=HERE.parents[1]/'reports'/folder/'figures'/name
    path.parent.mkdir(parents=True,exist_ok=True)
    return path

for lang in ['en','pt']:
    names=['Separated','Overlapping','Elongated'] if lang=='en' else ['Separada','Sobreposta','Alongada']
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.8),layout='constrained')
    for fam,label,color in zip(['separated','overlapping','elongated'],names,['#1f77b4','#ff7f0e','#2ca02c']):
        r=sorted([x for x in rows if x['family']==fam],key=lambda x:int(x['n']))
        n=np.array([int(x['n']) for x in r]);q=np.array([float(x['expected_phase_calls_mean']) for x in r]);k=np.array([float(x['updates_mean'])/int(x['n']) for x in r])
        axes[0].loglog(n,q,'o-',label=label,color=color)
        axes[1].loglog(n,k,'o-',label=label,color=color)
    axes[0].loglog(n,n.astype(float)**2,'k--',label='Classical positions: N²' if lang=='en' else 'Posições clássicas: N²')
    h,l=axes[0].get_legend_handles_labels()
    h.append(Line2D([0],[0],color='#555',lw=1.5))
    l.append('Expected phase calls: Qφ' if lang=='en' else 'Chamadas de fase esperadas: Qφ')
    axes[0].legend(h,l,fontsize=8,loc='upper left');axes[1].legend(fontsize=8)
    axes[0].set_ylabel('Expected phase calls / positions' if lang=='en' else 'Chamadas esperadas / posições')
    axes[1].set_ylabel('Mean updates per source: U/N' if lang=='en' else 'Média de atualizações por conquistador: U/N')
    for ax in axes:
        ax.set_xlabel('Number of training nodes N' if lang=='en' else 'Número de nós de treinamento N');ax.grid(True,which='major',alpha=.22)
    name='scaling' if lang=='en' else 'scaling_pt'
    fig.savefig(output_path(f'{name}.pdf'));fig.savefig(output_path(f'{name}.png'),dpi=180);plt.close(fig)
