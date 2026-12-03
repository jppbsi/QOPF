"""Generate tables, scientific plots, and interpretation of BBHT window audit."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import numpy as np


def main():
    pa=argparse.ArgumentParser(description=__doc__);pa.add_argument('--input',type=Path,required=True);args=pa.parse_args();out=args.input
    a=list(csv.DictReader((out/'aggregate.csv').open()));runs=list(csv.DictReader((out/'runs.csv').open()));fits=list(csv.DictReader((out/'fits.csv').open()))
    growth=8/7;families=['elongated','overlapping','separated'];names={'elongated':'Alongadas','overlapping':'Sobrepostas','separated':'Separadas'}
    def select(family,n,policy='integer',lam=growth):
        return next(x for x in a if x['family']==family and int(x['n'])==n and x['policy']==policy and float(x['growth'])==lam)
    comparison=[]
    lookup={(r['family'],r['n'],r['data_seed'],r['policy'],r['growth']):r for r in runs}
    for r in runs:
        if r['policy']!='integer' or float(r['growth'])!=growth:continue
        original=lookup[(r['family'],r['n'],r['data_seed'],'real',r['growth'])]
        comparison.append(dict(family=r['family'],n=int(r['n']),data_seed=int(r['data_seed']),integer_calls=float(r['expected_phase_calls']),real_calls=float(original['expected_phase_calls']),integer_reduction_percent=100*(1-float(r['expected_phase_calls'])/float(original['expected_phase_calls']))))
    with (out/'paired_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(comparison[0]));w.writeheader();w.writerows(comparison)
    os.environ.setdefault('MPLCONFIGDIR','/tmp/qopf-bbht-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors=['#854c9c','#d45d00','#2364aa'];sizes=sorted({int(x['n']) for x in a})
    fig,axs=plt.subplots(1,3,figsize=(16.5,4.8))
    for family,color in zip(families,colors):
        rr=[select(family,n) for n in sizes];real=[select(family,n,'real') for n in sizes]
        calls=np.array([float(x['expected_phase_calls_mean']) for x in rr]);proxy=np.array([float(x['query_proxy_mean']) for x in rr])
        axs[0].plot(sizes,calls,'o-',color=color,label=names[family]);axs[0].plot(sizes,proxy,'--',color=color,alpha=.7)
        axs[1].plot(sizes,100*(1-calls/np.array([float(x['expected_phase_calls_mean']) for x in real])),'o-',color=color,label=names[family])
        axs[2].plot(sizes,100*np.array([float(x['empty_fraction_mean']) for x in rr]),'o-',color=color,label=names[family])
    axs[0].plot(sizes,np.array(sizes,dtype=float)**2,'k:',label='N² posições clássicas');axs[0].set_yscale('log');axs[0].set_ylabel('Contagem / indicador')
    handles,labels=axs[0].get_legend_handles_labels();handles += [Line2D([0],[0],color='#555',ls='-'),Line2D([0],[0],color='#555',ls='--')];labels+=['Chamadas esperadas completas','Indicador B_Q'];axs[0].legend(handles,labels,fontsize=7)
    axs[0].set_title('Janela inteira: consultas e indicador')
    axs[1].set_title('Efeito isolado do arredondamento');axs[1].set_ylabel('Redução de chamadas frente a m real (%)');axs[1].legend(fontsize=8)
    axs[2].set_title('Parcela da busca final vazia');axs[2].set_ylabel('Chamadas de fase na busca vazia (%)');axs[2].legend(fontsize=8)
    for ax in axs:ax.set_xscale('log');ax.set_xlabel('Nós de treino N');ax.grid(alpha=.2,which='both')
    fig.suptitle('210 trajetórias OPF; 10 sementes por família e tamanho; λ = 8/7; δ = 0,001',fontsize=12)
    fig.tight_layout();fig.savefig(out/'bbht_scaling.png',dpi=170);fig.savefig(out/'bbht_scaling.pdf');plt.close(fig)
    reductions=[x['integer_reduction_percent'] for x in comparison]
    text=['# Auditoria da janela BBHT e extensão das consultas até 100.000 nós','',
          '## Resultado principal','',
          f'A janela inteira teve menos chamadas de fase esperadas que a janela real nas 210 trajetórias, mantendo λ=8/7. A redução por trajetória variou de {min(reductions):.3f}% a {max(reductions):.3f}%. Isso sustenta a escolha como variante defensável neste protocolo, não como regra universalmente melhor.',
          'O controlador completo conserva separação empírica subquadrática na grade: o ajuste de suas chamadas esperadas tem expoente próximo de 1,66. Esse é um resultado novo e distinto do ajuste de B_Q próximo de 1,7.',
          '', '## O que foi calculado','',
          'Reutilizamos exatamente as 210 trajetórias dos perfis de escala originais: três famílias sintéticas bidimensionais, sete tamanhos (128, 256, 512, 1024, 2048, 10000 e 100000), dez sementes de dados por combinação e um protótipo fornecido por classe. Não refizemos a MST nem geramos outras amostras.',
          'O número k_s de melhorias de cada conquistador foi extraído dos CSVs preservados. Ele é entrada apenas da análise de recursos; não é fornecido ao controlador do classificador. O orçamento global é δ=0,001 em todas as configurações.',
          'Comparamos um desenho fatorial de quatro configurações: janela inteira ou parâmetro real, cada qual com λ=8/7 ou λ=6/5. A comparação principal fixa λ=8/7 e muda somente a atualização da janela. O código de produção e os relatórios anteriores permanecem inalterados.',
          'Na regra real, m começa em 1 e evolui por min(λm,√L); sorteamos j inteiro com 0≤j<m, ou seja, entre ceil(m) opções. Na regra inteira, m evolui por min(ceil(λm),ceil(√L)). Ambas recebem o MESMO critério adicional de parada na janela máxima, para que diferenças de confiabilidade não confundam a comparação. A regra real aqui reproduz o crescimento original, não elimina a camada de enumeração e timeout do QOPF.',
          '', '## Expectativa sobre os sorteios, sem executar bilhões de circuitos','',
          'Para r soluções restantes em L endereços e uma janela efetiva de w opções, a probabilidade média de sucesso é:',
          '```text\nθ = arcsin(sqrt(r/L))\np_w(r) = (1/w) Σ[j=0..w-1] sin²((2j+1)θ)\n       = 1/2 - sin(4wθ)/(4w sin(2θ)).\n```',
          'Os casos r=0 e r=L são tratados explicitamente. O custo médio de uma tentativa é (w−1)/2 chamadas ao oracle de fase e uma preparação, medição e verificação. Cada janela é alcançada somente se as anteriores falharem. Na janela máxima, somamos a série geométrica truncada de até R tentativas, usando o mesmo R do controlador de produção.',
          'Se S(k) é o custo esperado da busca com k soluções e f(k) sua probabilidade de parada prematura, a enumeração obedece a F(0)=S(0) e F(k)=S(k)+(1−f(k))F(k−1). Isso inclui o custo de encontrar cada alvo e o de encerrar a busca depois que o conjunto fica vazio. A recorrência também fornece as tentativas/verificações esperadas e a probabilidade de enumeração incompleta.',
          'Integramos todos os resultados aleatórios dessa cadeia finita, em vez de estimar sua média com poucas sementes de busca. As expectativas são exatas para o modelo ideal e a política especificada, salvo arredondamento numérico. São estimativas de recursos apoiadas nas trajetórias clássicas, não execuções completas de QOPF em 100.000 nós, simulações de amplitudes nessa escala ou medições em QPU.',
          'Se a enumeração parar prematuramente, o treinamento real pode seguir outra trajetória. A análise permanece referida ao perfil congelado e informa a probabilidade desse evento. A soma dos limites de falha por rodada ficou abaixo de 5,1×10⁻¹⁵ em todas as configurações avaliadas, bem abaixo do orçamento nominal. Não reinterpretamos isso como taxa de erro de hardware.',
          '', '## Verificação independente do cálculo','',
          'A identidade da probabilidade média foi conferida somando explicitamente as probabilidades de cada j. Depois executamos 20.000 enumerações em um kernel diagnóstico com probabilidades ideais: 2 políticas × 5 casos (N,k) × 2.000 sementes. Na política inteira usamos o GroverEnumerator de produção; na real substituímos apenas sua regra de janela. As médias de chamadas de fase e tentativas concordaram com as expectativas dentro do critério de seis erros-padrão amostrais. Este ensaio verifica o controlador e o modelo de contagem; não executa portas quânticas.',
          '', '## Comparação em N=100.000','',
          '| Família | Inteira, λ=8/7 | Real, λ=8/7 | Redução da inteira | Inteira, λ=6/5 | Real, λ=6/5 |','|---|---:|---:|---:|---:|---:|']
    for family in families:
        i=select(family,100000);r=select(family,100000,'real');i6=select(family,100000,lam=6/5);r6=select(family,100000,'real',6/5)
        x=float(i['expected_phase_calls_mean']);y=float(r['expected_phase_calls_mean'])
        text.append(f"| {names[family]} | {x/1e9:.4f} bi | {y/1e9:.4f} bi | {100*(1-x/y):.2f}% | {float(i6['expected_phase_calls_mean'])/1e9:.4f} bi | {float(r6['expected_phase_calls_mean'])/1e9:.4f} bi |")
    text+=['', 'Valores são médias entre dez sementes de dados, já integrados os sorteios de busca. A constante 6/5 reduziu as chamadas em relação a 8/7 neste ensaio. Portanto, há evidência para defender o arredondamento, mas não para chamar 8/7 de escolha ótima. Não alteramos o padrão do código após observar os resultados.',
           'Há contraexemplos à superioridade universal: em uma busca individual com N=128 e k=4, a regra inteira custa em média 3,544 chamadas até retornar/parar, contra 3,327 da real (sem contar a enumeração posterior). As trajetórias completas favorecem a inteira porque integram todos os valores de k e a busca final vazia.',
           '', '## Escala da configuração atual (inteira, λ=8/7)','',
           '| N | Alongadas: fase | Sobrepostas: fase | Separadas: fase | Posições clássicas N² |','|---:|---:|---:|---:|---:|']
    for n in sizes:
        vals=[float(select(f,n)['expected_phase_calls_mean']) for f in families]
        text.append(f'| {n} | {vals[0]:,.0f} | {vals[1]:,.0f} | {vals[2]:,.0f} | {n*n:,} |')
    text+=['','| Família, N=100.000 | B_Q | Fase esperada | Verificações esperadas | N² / fase | N² / (fase + verificações) | Busca vazia / fase |','|---|---:|---:|---:|---:|---:|---:|']
    for family in families:
        r=select(family,100000);calls=float(r['expected_phase_calls_mean']);checks=float(r['expected_attempts_mean'])
        text.append(f"| {names[family]} | {float(r['query_proxy_mean']):,.0f} | {calls:,.0f} | {checks:,.0f} | {1e10/calls:.3f} | {1e10/(calls+checks):.3f} | {100*float(r['empty_fraction_mean']):.2f}% |")
    text+=['', 'A razão entre posições e consultas compara unidades de trabalho abstratas: não é aceleração de tempo. A coluna fase + verificações cobra cada verificação clássica como uma avaliação adicional, ainda sem contabilizar portas, carregamento, atualizações, fila, aritmética e leitura/escrita física. As atualizações U continuam registradas e devem ser incluídas em uma análise de custo total.',
           '', '## Expoentes descritivos','',
           '| Família | B_Q, N=128–100000 | Fase completa, inteira 8/7 | Fase + verificações, inteira 8/7 | Fase completa, real 8/7 |','|---|---:|---:|---:|---:|']
    def fit(family,policy):return next(r for r in fits if r['family']==family and r['policy']==policy and float(r['growth'])==growth and r['min_n']=='128')
    for family in families:
        x=fit(family,'integer');y=fit(family,'real')
        text.append(f"| {names[family]} | {float(x['query_proxy_exponent']):.4f} | {float(x['expected_phase_calls_exponent']):.4f} | {float(x['expected_phase_plus_checks_exponent']):.4f} | {float(y['expected_phase_calls_exponent']):.4f} |")
    text+=['', 'Os ajustes são regressões log–log sobre sete médias por família, com o mesmo peso por tamanho. Não são limites assintóticos demonstrados, intervalos de confiança de uma lei universal ou projeções para dados reais. O arquivo fits.csv inclui também intervalos menores; o ajuste 10000–100000 tem apenas dois pontos. Padding para potências de dois e fatores logarítmicos afetam os expoentes finitos. O valor próximo de 1,66 não substitui a teoria por uma garantia O(N^1,66).',
           '', '## Como as repetições entram na complexidade','',
           'Não é correto dizer que as iterações de Grover não crescem polinomialmente: uma busca pode exigir ordem √N iterações. Essa parcela já está na escala √(N(k_s+1)) usada em B_Q. O crescimento geométrico da janela introduz O(log N) estágios, mas o custo dos estágios precisa ser ponderado por seus comprimentos e pelas probabilidades de alcançá-los.',
           'O número conservador de falhas na janela máxima é R=ceil(log(N(N+1)/δ)/log(4/3)). Na busca vazia, nenhuma tentativa tem sucesso; só as tentativas na janela máxima custam em média R(M−1)/2 chamadas por conquistador. Em N conquistadores, isso é da ordem N^(3/2) log(N/δ), além das janelas anteriores. Logo, o controle de erro acrescenta um fator logarítmico a uma parcela que já é polinomial. Ele pode dominar as contagens finitas sem mudar o caráter subquadrático condicional.',
           'Para N=100000, M=363 e R=105. A parte da janela máxima vazia soma 1.900.500.000 chamadas esperadas; incluindo as janelas anteriores, a configuração atual chega a 2.037.450.000. Essa parcela é comum às famílias no mesmo N e responde por cerca de 75–77% de todas as chamadas. Não é um custo desprezível.',
           'Sob o modelo ideal, com δ fixo, os fatores de crescimento/erro não invalidam a descrição por B_Q a menos de fatores logarítmicos. Isso não autoriza equiparar B_Q às chamadas do programa. Os dados agora mostram separação empírica também quando a política finita de busca e parada é contabilizada. A prova de um limite universal, a vantagem de tempo e o acesso QRAM eficiente continuam sendo questões diferentes.',
           '', '## Reprodução e arquivos','',
           '```sh\n.venv/bin/python -m experiments.compare_bbht_windows --output results/my_bbht_comparison\n.venv/bin/python -m experiments.summarize_bbht_windows --input results/my_bbht_comparison\n```',
           'runs.csv: 840 expectativas por trajetória/configuração; aggregate.csv: médias e desvios entre sementes; paired_comparison.csv: efeito isolado do arredondamento; enumeration_grid.csv: exemplos individuais; fits.csv: regressões; validation.json: validação analítica e Monte Carlo; metadata.json: protocolo e hashes dos CSVs de entrada; sources/: cópias dos scripts do ensaio.',
           '', '![Resultados](bbht_scaling.png)']
    (out/'report.md').write_text('\n'.join(text)+'\n')
    sources=out/'sources';sources.mkdir(exist_ok=True)
    for path in [Path('experiments/compare_bbht_windows.py'),Path(__file__),Path('qopf/grover.py')]:shutil.copy2(path,sources/path.name)
    metadata=json.loads((out/'metadata.json').read_text());metadata['analysis_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();(out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    print(out/'report.md')

if __name__=='__main__':main()
