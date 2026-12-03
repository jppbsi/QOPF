# Estimativa de escala do simulador QOPF por coordenadas

Esta é uma estimativa do executor clássico compilado de portas, não um treinamento QOPF completo nas bases grandes e não uma previsão de tempo de QPU. Foram executados kernels reais de leitura QRAM ideal, distância reversível, comparações, fase, inversão e difusão em estados conjuntos esparsos dos tamanhos indicados.

## Protocolo

Cinco classes sintéticas, 20 atributos, semente de dados 2026. Centros fixos por atributo entre 15% e 85% da faixa; ruído normal com desvio de 10% da faixa; arredondamento e limitação a inteiros em [0,127]. São até sete bits por coordenada, sem padronização posterior. N representa amostras de TREINO, não tamanho total antes do holdout.

Para cada N, medimos três conquistadores (índices inicial, central e final), com uma iteração de aquecimento e cinco medições de três iterações, dividindo o tempo por três. A média das três medianas é o tempo por iteração usado abaixo. Os custos iniciais dos protótipos são zero e os demais infinito; os três conquistadores medidos têm custo fixado em zero. Essa amostragem não cobre todos os conteúdos possíveis dos registradores.

Executamos separadamente OPF clássico com MST e distâncias sob demanda para obter os k_s de cada rodada. Esses perfis servem SOMENTE à projeção de recursos; não são dados fornecidos ao oracle QOPF.

O controlador BBHT real foi executado em um modelo diagnóstico que usa a probabilidade ideal sin²((2j+1)arcsin(sqrt(r/L))) de cada tentativa. O controlador não recebe r; o modelo de recursos conhece a quantidade restante para sortear sucesso ou falha, sem executar amplitudes ou portas. Usamos três sementes desse modelo, erro global alvo 0,001 e a regra conservadora de parada do código. Todas as enumerações do modelo recuperaram a quantidade esperada. O sorteio reproduz a distribuição de sucesso, não os mesmos endereços ou a mesma sequência aleatória de uma execução completa.

## Medições e projeções

| Nós de treino | Qubits de processamento | Tempo por iteração | Consultas projetadas | Tempo projetado do simulador | OPF clássico medido |
|---:|---:|---:|---:|---:|---:|
| 1000 | 208 | 9.76 ms | 1.27 milhões | 3.43 h | 0.08 s |
| 5000 | 214 | 62.91 ms | 21.21 milhões | 15.44 dias | 1.35 s |
| 10000 | 215 | 129.59 ms | 63.71 milhões | 95.55 dias | 5.00 s |

Tempo projetado = número médio de consultas do modelo × tempo medido por iteração. É a parcela dominante de simulação do kernel; inicialização, preparação/medição adicionais, compilação de programas, controle, atualizações e I/O não são contabilizados integralmente. Tempos de host, conteúdo dos dados, precisão e backend podem mudar as previsões. As três fontes medidas não fornecem um intervalo de confiança para todo o treinamento. Não reutilizamos N^1,7 das famílias 2D como se fosse uma lei universal em 20D.

## Calibração do modelo de consultas

O mesmo modelo foi aplicado às trajetórias reais já registradas em Iris e Wine:
- iris: média registrada 36753.3; modelo 36848.8; diferença 0.26%.
- wine: média registrada 44159.3; modelo 44099.9; diferença -0.13%.

Essa concordância valida a implementação do modelo de contagem nesses casos; não transforma os tempos projetados para bases grandes em execuções completas.

## O custo da parada conservadora

Cada rodada termina procurando possíveis melhorias restantes. Quando o conjunto fica vazio, o controlador repete tentativas na janela máxima para limitar a probabilidade de parar cedo. A expectativa dessa última busca é calculada pelas janelas e pelo orçamento global de erro. Nos perfis medidos, ela corresponde a cerca de 95–96% das consultas projetadas. O indicador B_Q e uma contagem finita de consultas com confiabilidade global são quantidades diferentes. Melhorar essa política é uma direção concreta de otimização; não se deve simplesmente eliminar as repetições e manter a mesma alegação de confiabilidade.

## Memória, simulação e vantagem quântica

O estado permanece estruturado como soma_t alpha_t |t>|g_s(t)>, com L endereços, e não como um estado arbitrário com 2^Q_proc amplitudes. A capacidade de memória do simulador cresce com L e a largura dos rótulos. Entretanto, o simulador visita os ramos: uma consulta simulada não custa o mesmo que uma consulta coerente em hardware. O backend compilado agrupa ramos em palavras de 64 bits; isso melhora constantes, sem remover a dependência do trabalho de simulação em N.

Para precisão e dimensão fixas, uma descrição útil é T_sim ~ R(N) × N × custo_aritmético, ressalvando agrupamento por palavras, outros blocos, padding e implementações. Na QPU com acesso coerente eficiente, a consulta não precisa percorrer classicamente os N endereços. Se R(N) tivesse escala empírica N^1,7, a execução de portas no simulador poderia crescer aproximadamente como N^2,7, enquanto o modelo ideal da conquista continuaria ~N^1,7 vezes o custo do oracle. Isso é uma relação condicional, não um novo expoente demonstrado por estes três pontos.

Esses tempos NÃO são um limite inferior para toda simulação clássica possível. Um simulador que reconheça semanticamente Grover pode testar classicamente os alvos uma vez, guardar marcações e reproduzir a distribuição sem reaplicar todas as portas a cada iteração. Esse procedimento aproxima o trabalho da varredura clássica; não constitui uma aceleração do OPF nem o experimento de portas executado aqui.

Ser simulável em tempo polinomial não exclui uma aceleração polinomial: tanto OPF quadrático quanto a proposta condicional subquadrática são polinomiais. A busca de Grover fornece o exemplo básico: O(sqrt(N)) consultas quânticas para uma solução não estruturada versus trabalho clássico linear. A dificuldade exponencial de simular um estado genérico não é requisito para esse tipo de vantagem. [Grover, 1996](https://arxiv.org/abs/quant-ph/9605043).

## O que significariam 100 qubits lógicos?

Na arquitetura atual, Q_proc=q+d*b+3*p+4. Com 20 atributos de até sete bits, medimos 208–215 qubits de processamento. Uma QPU com 100 qubits lógicos não comportaria esses circuitos sem modificar a aritmética ou a codificação. Com apenas dois bits por atributo e p=8, caberiam 78 qubits para N=1000 e 82 para N=10000, mas cada atributo teria somente quatro níveis: seria outro protocolo de precisão, cujo efeito preditivo precisaria ser avaliado. Em ambos os casos, memória QRAM, roteamento e correção de erros ficam fora da contagem.

Qubits não determinam tempo de hardware. Precisamos da profundidade após decomposição de MCX, tempo das portas, custo das leituras coerentes e das escritas, medições e controle. Os programas medidos já contêm aproximadamente 14–17 mil portas lógicas no cálculo direto da distância por fonte, antes da inversão, comparação, QRAM e decomposição nativa.

Como cenário puramente aritmético, se um oracle inteiro mais difusão custasse 1 microssegundo, as contagens projetadas corresponderiam a cerca de 1,27 s, 21,2 s e 63,7 s, antes dos custos compartilhados e demais operações. Isso NÃO é uma estimativa de uma QPU real nem uma suposição de que dezenas de milhares de portas possam ser executadas nesse intervalo. É apenas a aplicação de T=R*t_oracle. A comparação decisiva é com o melhor OPF clássico, não com o tempo muito maior de um simulador quântico.

QRAM eficiente é uma condição central do modelo de acesso e tem arquiteturas propostas, mas não fornece sozinha uma garantia de vantagem total. Preparação de dados, atualização de custos, volume de melhorias, aritmética, controle de erro e seleção dos protótipos precisam satisfazer os custos assumidos. A MST desta implementação continua clássica e quadrática. [Giovannetti, Lloyd e Maccone, 2008](https://arxiv.org/abs/0708.1879).

## Reprodução

```sh
.venv/bin/python -m experiments.estimate_coordinate_scale --sizes 1000 5000 10000 --features 20 --bits 7 --output results/my_scale_estimate
```

Esse comando mede kernels e projeta recursos; não executa o treinamento quântico completo. O backend requer g++ no Linux/WSL. Para treinar acima de 4096 nós usando a API completa, também é necessário aumentar explicitamente SearchConfig.max_index_qubits: esse limite é uma proteção de software, não uma barreira de memória quântica.
