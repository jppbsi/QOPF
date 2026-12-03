"""Build vector diagrams documenting the implemented classical/quantum interface."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
HERE=Path(__file__).resolve().parent
COL={'classical':'#e6eef6','quantum':'#ffe3bd','memory':'#e3efdc'}
def box(ax,x,y,w,h,text,kind='classical',dashed=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015',facecolor=COL[kind],edgecolor='#456',linewidth=1,linestyle='--' if dashed else '-'))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9)
def arrow(ax,a,b,text=None):
    ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':'#456','lw':1.15})
    if text:ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+.035,text,fontsize=8,ha='center')

def output_path(name):
    name=Path(name).name
    folder='portugues' if Path(name).stem.endswith('_pt') else 'english'
    path=Path(__file__).resolve().parents[2]/'reports'/folder/'figures'/name
    path.parent.mkdir(parents=True,exist_ok=True)
    return path

for lang in ['en','pt']:
    fig,ax=plt.subplots(figsize=(10.5,2.8));ax.set(xlim=(-.04,1.04),ylim=(-.04,1.03));ax.axis('off')
    labels=(['Numeric input\nand encoding','Classical MST\nprototypes','Classical queue\nselect source s','Quantum kernel\nread, search, measure','Classical updates\ncost, label, queue','Trained forest\nand classical prediction'] if lang=='en' else ['Entrada numérica\ne codificação','Protótipos por\nMST clássica','Fila clássica\nselecionar s','Kernel quântico\nler, buscar, medir','Atualizações clássicas\ncusto, rótulo, fila','Floresta treinada\ne predição clássica'])
    coords=[(.02,.63),(.38,.63),(.74,.63),(.74,.11),(.38,.11),(.02,.11)]
    for i,((x,y),label) in enumerate(zip(coords,labels)):box(ax,x,y,.24,.25,label,'quantum' if i==3 else 'classical')
    arrow(ax,(.26,.755),(.38,.755));arrow(ax,(.62,.755),(.74,.755));arrow(ax,(.86,.63),(.86,.36));arrow(ax,(.74,.235),(.62,.235));arrow(ax,(.38,.235),(.26,.235),'finished' if lang=='en' else 'concluído')
    ax.plot([.5,.5,.68,.68],[.36,.47,.47,.755],color='#456',lw=1)
    arrow(ax,(.68,.755),(.74,.755))
    ax.text(.59,.50,'next source' if lang=='en' else 'próximo s',fontsize=8,ha='center')
    ax.text(.86,.025,'Ideal QRAM access' if lang=='en' else 'Acesso à QRAM ideal',fontsize=8,ha='center',color='#36572d')
    fig.savefig(output_path(f'pipeline_{lang}.pdf'),bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,2.25));ax.set(xlim=(-.03,1.04),ylim=(0,1));ax.axis('off')
    labels=(['Read\nideal QRAM','Compute\ndistance','Compare\nA and B','Mark\nphase','Undo\ncomparisons','Undo\ndistance','Inverse read\nideal QRAM'] if lang=='en' else ['Ler\nQRAM ideal','Calcular\ndistância','Comparar\nA e B','Marcar\nfase','Desfazer\ncomparações','Desfazer\ndistância','Leitura inversa\nQRAM ideal'])
    for i,label in enumerate(labels):
        x=i*.148;kind='memory' if i in (0,6) else 'quantum'
        box(ax,x,.36,.125,.39,label,kind,dashed=False)
        if i<6:arrow(ax,(x+.125,.555),(x+.148,.555))
    ax.text(.505,.92,'Input: address superposition + zero work registers' if lang=='en' else 'Entrada: superposição de endereços + auxiliares zerados',ha='center',fontsize=10)
    ax.text(.505,.015,'Output: marked phases + zero work registers' if lang=='en' else 'Saída: fases marcadas + auxiliares zerados',ha='center',fontsize=10)
    fig.savefig(output_path(f'oracle_{lang}.pdf'),bbox_inches='tight');plt.close(fig)
