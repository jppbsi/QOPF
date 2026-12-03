"""Generate logical gate diagrams used in the arithmetic walkthrough."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Rectangle
P=Path(__file__).resolve().parent


def output_path(name):
    name=Path(name).name
    folder='portugues' if Path(name).stem.endswith('_pt') else 'english'
    path=Path(__file__).resolve().parents[2]/'reports'/folder/'figures'/name
    path.parent.mkdir(parents=True,exist_ok=True)
    return path

def draw(kind,lang):
 fig,ax=plt.subplots(figsize=(8.5,2.7));ax.set_xlim(-1,5.5);ax.set_ylim(-.9,3.9);ax.axis('off')
 labels=['r₃','r₂','r₁','r₀'] if kind=='increment' else ['V','F','A','B']
 for i,name in enumerate(labels):
  y=3-i;ax.plot([-.3,5],[y,y],color='#637589',lw=1);ax.text(-.55,y,name,ha='right',va='center',fontsize=13)
 def controlled(x,ctrl,tgt):
  ys=[3-i for i in [*ctrl,tgt]];ax.plot([x,x],[min(ys),max(ys)],color='#18344b',lw=1.4)
  for i in ctrl:ax.add_patch(Circle((x,3-i),.055,color='#18344b'))
  y=3-tgt;ax.add_patch(Circle((x,y),.115,facecolor='white',edgecolor='#18344b',lw=1.4));ax.plot([x-.115,x+.115],[y,y],color='#18344b');ax.plot([x,x],[y-.115,y+.115],color='#18344b')
 def box(x,tgt,t):
  y=3-tgt;ax.add_patch(Rectangle((x-.17,y-.23),.34,.46,facecolor='#e5eef7',edgecolor='#18344b'));ax.text(x,y,t,ha='center',va='center',fontsize=11)
 if kind=='increment':
  for x,cs,t in [(0,[3,2,1],0),(1.3,[3,2],1),(2.6,[3],2)]:controlled(x,cs,t)
  box(3.9,3,'X'); names=['MCX','CCX','CNOT','X'];xx=[0,1.3,2.6,3.9]
  title='Soma de 1 módulo 16: executar da esquerda para a direita' if lang=='pt' else 'Addition by 1 modulo 16: execute from left to right'
 else:
  box(0,1,'X');box(1,3,'H');controlled(2,[0,1,2],3);box(3,3,'H');box(4,1,'X');names=['X(F)','H(B)','MCX','H(B)','X(F)'];xx=[0,1,2,3,4]
  title='Marcação de fase: V = 1, F = 0, A = B = 1' if lang=='pt' else 'Phase marking: V = 1, F = 0, A = B = 1'
 for x,t in zip(xx,names):ax.text(x,-.53,t,ha='center',fontsize=10)
 ax.text(2,3.72,title,ha='center',fontsize=11)
 fig.savefig(output_path(f'{kind}_{lang}.pdf'),bbox_inches='tight');plt.close(fig)
for lang in ['pt','en']:
 for kind in ['increment','phase']:draw(kind,lang)
