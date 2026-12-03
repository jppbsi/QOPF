"""Summarize measured GPU/CPU pilots without presenting a full 10M run."""
from pathlib import Path
import json,csv,shutil,hashlib,zipfile,os
import numpy as np

def main():
 out=Path('results/profile_10m_feasibility_v1');out.mkdir(exist_ok=True)
 short=json.loads(Path('results/profile_10m_gpu_feasibility_v1/measurements.json').read_text())
 long=json.loads(Path('results/profile_10m_gpu_extended_v1/measurement.json').read_text())
 edge=json.loads(Path('results/profile_10m_gpu_feasibility_v1/edge_validation.json').read_text())
 assert edge['all_equal'] and len(short['checks'])==9
 prefix_hours=long['round_seconds']/long['sources']*long['n']/3600
 tail_hours=float(np.mean([r['last_1024_seconds'] for r in long['segments'][-4:]]))/1024*long['n']/3600
 measured=[]
 for r in short['runs']:
  if r['n']>=100000:measured.append(r)
 projection={'entire_initial_prefix_rate_hours':prefix_hours,'last_four_blocks_rate_hours':tail_hours,
             'nonqueue_only_rate_hours':(long['round_seconds']-long['queue_seconds'])/long['sources']*long['n']/3600,
             'confidence_interval':False,'full_10m_training_executed':False,
             'note':'Mechanical rate scenarios, not validated full-run predictions. Only 0.16384% of one trace measured. Early and late improvement rates differ.'}
 (out/'projections.json').write_text(json.dumps(projection,indent=2))
 (out/'measurements.json').write_text(json.dumps({'short_pilots':measured,'extended_pilot':long,'edge_validation':edge},indent=2))
 lines=['# Viabilidade de perfilamento OPF com 10 milhões de pontos','',
 '## Conclusão','',
 'O conjunto de 10 milhões de pontos cabe confortavelmente na RTX 5070 de 12 GB e no processo host. Um protótipo GPU com fila indexada em CPU executou 16.384 rodadas reais em 101,70 s. Isso torna plausível uma execução isolada em escala de horas; não medimos o treinamento completo e não garantimos seu tempo.',
 f'Projetar a taxa do prefixo inteiro para 10 milhões de rodadas dá {prefix_hours:.2f} h; usar os últimos quatro blocos dá {tail_hours:.2f} h. São dois cenários de taxa constante, não limites nem intervalo de confiança. Uma campanha de 30 execuções equivaleria mecanicamente a {30*tail_hours/24:.1f}–{30*prefix_hours/24:.1f} dias em uma GPU, se essas taxas persistissem.',
 '', '## O que foi executado','',
 '- Hardware: RTX 5070, 12 GB de VRAM; host i7-14700K, WSL/Linux com aproximadamente 15 GiB de RAM disponível ao sistema.',
 '- Mesmas famílias sintéticas do estudo, duas coordenadas float64, três classes e um protótipo fornecido por classe. Nenhuma MST foi executada.',
 '- Validação completa nas três famílias em N=128, 1024 e 10000 contra o perfilador C++ original com fila de entradas obsoletas.',
 '- Comparação CPU indexada versus GPU em uma trajetória completa de N=100000 e prefixos de 256 rodadas de N=1000000 e N=10000000, família sobreposta, semente zero.',
 '- Custos, predecessores, rótulos, contagens de atualização por nó, ordem dos conquistadores e k_s foram conferidos por igualdade exata nesses pares CPU/GPU.',
 '- Ensaio adicional de 16.384 rodadas (0,16384% das fontes) no conjunto de 10 milhões. O trecho longo não foi repetido integralmente na CPU; a comparação direta nesse N cobre as primeiras 256 rodadas.',
 '- Três casos adicionais de empates, coordenadas duplicadas/distâncias zero e tamanho irregular passaram. A validação detectou e corrigiu uma conversão de entradas inteiras no protótipo antes da entrega.',
 '', '## Tempos medidos','',
 '| N | Rodadas | CPU indexada | GPU híbrida |','|---:|---:|---:|---:|']
 for n in [100000,1000000,10000000]:
  rows=[r for r in measured if r['n']==n];cpu=next(r for r in rows if 'cpu' in r['kind']);gpu=next(r for r in rows if 'gpu' in r['kind'])
  lines.append(f"| {n} | {cpu['sources']} | {cpu['round_seconds']:.3f} s | {gpu['round_seconds']:.3f} s |")
 lines+=['','Os tempos acima são da conquista/prefixo, não incluem geração dos dados e incluem a fila, as transferências e a compactação no caso GPU. A GPU não foi mais rápida nos casos pequenos; em N=100000 ficou praticamente empatada com a CPU indexada. A vantagem só aparece no piloto maior. A CPU original de entradas obsoletas não é a coluna CPU desta tabela.',
         '', '## Detalhe do piloto ampliado em 10 milhões','',
         '| Parcela | Tempo medido |','|---|---:|',
         f"| Varredura e cálculo de distâncias na GPU | {long['scan_seconds']:.3f} s |",
         f"| Compactação dos alvos | {long['compact_seconds']:.3f} s |",
         f"| Transferências para CPU | {long['transfer_seconds']:.3f} s |",
         f"| Fila indexada e atualizações na CPU | {long['queue_seconds']:.3f} s |",
         f"| Total das rodadas | {long['round_seconds']:.3f} s |",
         f"| Melhorias efetivadas nesse prefixo | {long['improvements']:,} |",
         f"| Memória GPU em uso, incluindo contexto, ao medir | {long['device_memory_in_use_bytes_including_context']/2**30:.3f} GiB |",
         f"| Pico de RSS do processo host | {long['host_process_peak_rss_bytes']/2**30:.3f} GiB |",'',
         f"A fila consumiu {100*long['queue_seconds']/long['round_seconds']:.1f}% do tempo do prefixo. O início da trajetória concentra muitas melhorias: os 16.384 conquistadores produziram 1,356 bilhão de atualizações. Não podemos presumir que a média de melhorias desse trecho continue até o final. A parcela sem fila, extrapolada isoladamente, daria {projection['nonqueue_only_rate_hours']:.2f} h, mas isso não é uma previsão de execução nem um limite inferior para outros backends.",
         '', '## Implementação e preservação do experimento','',
         'A fila indexada mantém uma entrada ativa por nó. Cada melhoria renova o ticket FIFO, exatamente como a referência, mas reposiciona a entrada em vez de deixar uma antiga para descarte. O espaço da fila fica limitado a N; seus detalhes físicos não devem ser confundidos com os contadores lógicos de atualizações da referência.',
         'A GPU conserva coordenadas e custos e testa cada alvo em paralelo. O kernel realiza o filtro e a distância quadrática em float64, sem FMA. Compactamos os índices em ordem crescente e transferimos somente índices/valores melhorados. O C++ atualiza predecessor, rótulo e fila. A próxima fonte ainda é escolhida sequencialmente pela fila CPU. Não usamos float32, aproximação geométrica ou matriz de distâncias.',
         'O perfilador é clássico e continua examinando N posições por conquistador: otimiza constantes e hardware, preservando o objeto do experimento. Nenhuma porta ou circuito quântico foi executado. O futuro cálculo das consultas BBHT recebe apenas os k_s depois que a trajetória estiver completa.',
         '', '## Limitações e próximo passo','',
         'As medições grandes usam uma única família e semente. Prefixos e taxas iniciais não demonstram o custo do treinamento completo. Não existe novo expoente de escala para 10 milhões nem um novo ponto válido para o gráfico de chamadas quânticas completas.',
         'O protótipo ainda guarda a trajetória em memória e só salva seu resultado final. Antes de um trabalho de muitas horas, convém acrescentar gravação incremental e retomada do estado completo da fila, tickets, custos, rótulos e memória GPU. A extensão de 10 milhões não foi iniciada nesta investigação.',
         'A prioridade de desempenho passou a ser a fila CPU. Otimizar apenas o kernel de distância terá benefício limitado no prefixo medido. Uma seleção de fronteira na própria GPU ou outra fila exata pode ser investigada, preservando os empates, antes de uma campanha de muitas sementes.',
         '', '## Reprodução','',
         'Dependências opcionais estão em requirements-profile-gpu-lock.txt. Elas foram instaladas somente no ambiente do projeto. CuPy/RawKernel usa o driver CUDA; não é necessário Qiskit. GPU precisa estar exposta ao processo (o sandbox desta sessão bloqueia seu acesso; os ensaios GPU foram executados fora dele).',
         '```sh\n.venv/bin/python -m pip install -r requirements-profile-gpu-lock.txt\n.venv/bin/python -m experiments.gpu_profile_feasibility --gpu --large --output results/my_gpu_feasibility\n.venv/bin/python -m experiments.extended_gpu_profile_pilot --n 10000000 --sources 16384 --output results/my_10m_prefix\n.venv/bin/python -m experiments.validate_profile_acceleration --gpu --output results/my_gpu_edge_checks.json\n```',
         'As pastas de saída dos pilotos precisam ser novas. Os módulos experimentais estão separados do classificador e não alteram os relatórios atuais. Código: experiments/opf_indexed.cpp, opf_gpu_queue.cpp, gpu_profile_feasibility.py, extended_gpu_profile_pilot.py e validate_profile_acceleration.py.',
         '', 'Instalação de CuPy e componentes CUDA por wheels segue a [documentação oficial do CuPy](https://docs.cupy.dev/en/stable/install.html). Os números de desempenho deste relatório são medições locais, não especificações da documentação.',
         '', '![Piloto de 10 milhões](pilot.png)']
 (out/'report.md').write_text('\n'.join(lines)+'\n')
 os.environ.setdefault('MPLCONFIGDIR','/tmp/qopf-profile-mpl')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 seg=long['segments'];fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
 axs[0].plot([r['sources'] for r in seg],[r['last_1024_seconds'] for r in seg],'o-');axs[0].set_xlabel('Conquistadores já processados');axs[0].set_ylabel('Segundos por bloco de 1.024 rodadas');axs[0].set_title('Taxa medida no prefixo de N = 10 milhões');axs[0].grid(alpha=.2)
 keys=['scan_seconds','compact_seconds','transfer_seconds','queue_seconds'];axs[1].bar(['Varredura GPU','Compactação','Transferência','Fila CPU'],[long[k] for k in keys],color=['#2364aa','#854c9c','#d45d00','#b04a4a']);axs[1].set_ylabel('Segundos medidos');axs[1].set_title('Distribuição do tempo nas 16.384 rodadas');axs[1].tick_params(axis='x',labelrotation=15);axs[1].grid(axis='y',alpha=.2)
 fig.savefig(out/'pilot.png',dpi=170);fig.savefig(out/'pilot.pdf');plt.close(fig)
 src=out/'sources';src.mkdir(exist_ok=True)
 for f in ['gpu_profile_feasibility.py','opf_indexed.cpp','opf_gpu_queue.cpp','extended_gpu_profile_pilot.py','validate_profile_acceleration.py','summarize_profile_feasibility.py','native_profile.py','opf_profile.py','opf_native.cpp']:
  shutil.copy2(Path('experiments')/f,src/f)
 shutil.copy2('requirements-profile-gpu-lock.txt',out/'requirements-profile-gpu-lock.txt')
 with zipfile.ZipFile(out/'feasibility_sources_results.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in sorted(out.rglob('*')):
   if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(out))
  for folder in ['profile_10m_gpu_feasibility_v1','profile_10m_gpu_extended_v1']:
   for f in (Path('results')/folder).rglob('*'):
    if f.is_file() and f.suffix in ('.json','.csv','.py','.cpp'):z.write(f,str(Path('raw')/f.relative_to('results')))
 print(out/'report.md')
if __name__=='__main__':main()
