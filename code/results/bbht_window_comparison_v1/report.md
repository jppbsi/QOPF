# Auditoria da janela BBHT e extensão das consultas até 100.000 nós

## Resultado principal

A janela inteira teve menos chamadas de fase esperadas que a janela real nas 210 trajetórias, mantendo λ=8/7. A redução por trajetória variou de 1.112% a 4.310%. Isso sustenta a escolha como variante defensável neste protocolo, não como regra universalmente melhor.
O controlador completo conserva separação empírica subquadrática na grade: o ajuste de suas chamadas esperadas tem expoente próximo de 1,66. Esse é um resultado novo e distinto do ajuste de B_Q próximo de 1,7.

## O que foi calculado

Reutilizamos exatamente as 210 trajetórias dos perfis de escala originais: três famílias sintéticas bidimensionais, sete tamanhos (128, 256, 512, 1024, 2048, 10000 e 100000), dez sementes de dados por combinação e um protótipo fornecido por classe. Não refizemos a MST nem geramos outras amostras.
O número k_s de melhorias de cada conquistador foi extraído dos CSVs preservados. Ele é entrada apenas da análise de recursos; não é fornecido ao controlador do classificador. O orçamento global é δ=0,001 em todas as configurações.
Comparamos um desenho fatorial de quatro configurações: janela inteira ou parâmetro real, cada qual com λ=8/7 ou λ=6/5. A comparação principal fixa λ=8/7 e muda somente a atualização da janela. O código de produção e os relatórios anteriores permanecem inalterados.
Na regra real, m começa em 1 e evolui por min(λm,√L); sorteamos j inteiro com 0≤j<m, ou seja, entre ceil(m) opções. Na regra inteira, m evolui por min(ceil(λm),ceil(√L)). Ambas recebem o MESMO critério adicional de parada na janela máxima, para que diferenças de confiabilidade não confundam a comparação. A regra real aqui reproduz o crescimento original, não elimina a camada de enumeração e timeout do QOPF.

## Expectativa sobre os sorteios, sem executar bilhões de circuitos

Para r soluções restantes em L endereços e uma janela efetiva de w opções, a probabilidade média de sucesso é:
```text
θ = arcsin(sqrt(r/L))
p_w(r) = (1/w) Σ[j=0..w-1] sin²((2j+1)θ)
       = 1/2 - sin(4wθ)/(4w sin(2θ)).
```
Os casos r=0 e r=L são tratados explicitamente. O custo médio de uma tentativa é (w−1)/2 chamadas ao oracle de fase e uma preparação, medição e verificação. Cada janela é alcançada somente se as anteriores falharem. Na janela máxima, somamos a série geométrica truncada de até R tentativas, usando o mesmo R do controlador de produção.
Se S(k) é o custo esperado da busca com k soluções e f(k) sua probabilidade de parada prematura, a enumeração obedece a F(0)=S(0) e F(k)=S(k)+(1−f(k))F(k−1). Isso inclui o custo de encontrar cada alvo e o de encerrar a busca depois que o conjunto fica vazio. A recorrência também fornece as tentativas/verificações esperadas e a probabilidade de enumeração incompleta.
Integramos todos os resultados aleatórios dessa cadeia finita, em vez de estimar sua média com poucas sementes de busca. As expectativas são exatas para o modelo ideal e a política especificada, salvo arredondamento numérico. São estimativas de recursos apoiadas nas trajetórias clássicas, não execuções completas de QOPF em 100.000 nós, simulações de amplitudes nessa escala ou medições em QPU.
Se a enumeração parar prematuramente, o treinamento real pode seguir outra trajetória. A análise permanece referida ao perfil congelado e informa a probabilidade desse evento. A soma dos limites de falha por rodada ficou abaixo de 5,1×10⁻¹⁵ em todas as configurações avaliadas, bem abaixo do orçamento nominal. Não reinterpretamos isso como taxa de erro de hardware.

## Verificação independente do cálculo

A identidade da probabilidade média foi conferida somando explicitamente as probabilidades de cada j. Depois executamos 20.000 enumerações em um kernel diagnóstico com probabilidades ideais: 2 políticas × 5 casos (N,k) × 2.000 sementes. Na política inteira usamos o GroverEnumerator de produção; na real substituímos apenas sua regra de janela. As médias de chamadas de fase e tentativas concordaram com as expectativas dentro do critério de seis erros-padrão amostrais. Este ensaio verifica o controlador e o modelo de contagem; não executa portas quânticas.

## Comparação em N=100.000

| Família | Inteira, λ=8/7 | Real, λ=8/7 | Redução da inteira | Inteira, λ=6/5 | Real, λ=6/5 |
|---|---:|---:|---:|---:|---:|
| Alongadas | 2.7170 bi | 2.7850 bi | 2.44% | 2.6476 bi | 2.6944 bi |
| Sobrepostas | 2.6571 bi | 2.7242 bi | 2.46% | 2.5867 bi | 2.6351 bi |
| Separadas | 2.7137 bi | 2.7899 bi | 2.73% | 2.6405 bi | 2.6950 bi |

Valores são médias entre dez sementes de dados, já integrados os sorteios de busca. A constante 6/5 reduziu as chamadas em relação a 8/7 neste ensaio. Portanto, há evidência para defender o arredondamento, mas não para chamar 8/7 de escolha ótima. Não alteramos o padrão do código após observar os resultados.
Há contraexemplos à superioridade universal: em uma busca individual com N=128 e k=4, a regra inteira custa em média 3,544 chamadas até retornar/parar, contra 3,327 da real (sem contar a enumeração posterior). As trajetórias completas favorecem a inteira porque integram todos os valores de k e a busca final vazia.

## Escala da configuração atual (inteira, λ=8/7)

| N | Alongadas: fase | Sobrepostas: fase | Separadas: fase | Posições clássicas N² |
|---:|---:|---:|---:|---:|
| 128 | 46,691 | 46,472 | 45,942 | 16,384 |
| 256 | 141,774 | 140,953 | 139,017 | 65,536 |
| 512 | 461,371 | 457,289 | 452,962 | 262,144 |
| 1024 | 1,423,607 | 1,412,183 | 1,392,706 | 1,048,576 |
| 2048 | 4,456,595 | 4,401,322 | 4,385,861 | 4,194,304 |
| 10000 | 75,328,668 | 74,002,479 | 74,254,324 | 100,000,000 |
| 100000 | 2,717,022,455 | 2,657,102,261 | 2,713,652,115 | 10,000,000,000 |

| Família, N=100.000 | B_Q | Fase esperada | Verificações esperadas | N² / fase | N² / (fase + verificações) | Busca vazia / fase |
|---|---:|---:|---:|---:|---:|---:|
| Alongadas | 308,154,247 | 2,717,022,455 | 256,962,228 | 3.680 | 3.362 | 75.00% |
| Sobrepostas | 273,734,268 | 2,657,102,261 | 208,910,970 | 3.763 | 3.489 | 76.72% |
| Separadas | 292,061,669 | 2,713,652,115 | 215,596,960 | 3.685 | 3.414 | 75.10% |

A razão entre posições e consultas compara unidades de trabalho abstratas: não é aceleração de tempo. A coluna fase + verificações cobra cada verificação clássica como uma avaliação adicional, ainda sem contabilizar portas, carregamento, atualizações, fila, aritmética e leitura/escrita física. As atualizações U continuam registradas e devem ser incluídas em uma análise de custo total.

## Expoentes descritivos

| Família | B_Q, N=128–100000 | Fase completa, inteira 8/7 | Fase + verificações, inteira 8/7 | Fase completa, real 8/7 |
|---|---:|---:|---:|---:|
| Alongadas | 1.6926 | 1.6605 | 1.6385 | 1.6595 |
| Sobrepostas | 1.6824 | 1.6577 | 1.6346 | 1.6563 |
| Separadas | 1.7115 | 1.6629 | 1.6414 | 1.6616 |

Os ajustes são regressões log–log sobre sete médias por família, com o mesmo peso por tamanho. Não são limites assintóticos demonstrados, intervalos de confiança de uma lei universal ou projeções para dados reais. O arquivo fits.csv inclui também intervalos menores; o ajuste 10000–100000 tem apenas dois pontos. Padding para potências de dois e fatores logarítmicos afetam os expoentes finitos. O valor próximo de 1,66 não substitui a teoria por uma garantia O(N^1,66).

## Como as repetições entram na complexidade

Não é correto dizer que as iterações de Grover não crescem polinomialmente: uma busca pode exigir ordem √N iterações. Essa parcela já está na escala √(N(k_s+1)) usada em B_Q. O crescimento geométrico da janela introduz O(log N) estágios, mas o custo dos estágios precisa ser ponderado por seus comprimentos e pelas probabilidades de alcançá-los.
O número conservador de falhas na janela máxima é R=ceil(log(N(N+1)/δ)/log(4/3)). Na busca vazia, nenhuma tentativa tem sucesso; só as tentativas na janela máxima custam em média R(M−1)/2 chamadas por conquistador. Em N conquistadores, isso é da ordem N^(3/2) log(N/δ), além das janelas anteriores. Logo, o controle de erro acrescenta um fator logarítmico a uma parcela que já é polinomial. Ele pode dominar as contagens finitas sem mudar o caráter subquadrático condicional.
Para N=100000, M=363 e R=105. A parte da janela máxima vazia soma 1.900.500.000 chamadas esperadas; incluindo as janelas anteriores, a configuração atual chega a 2.037.450.000. Essa parcela é comum às famílias no mesmo N e responde por cerca de 75–77% de todas as chamadas. Não é um custo desprezível.
Sob o modelo ideal, com δ fixo, os fatores de crescimento/erro não invalidam a descrição por B_Q a menos de fatores logarítmicos. Isso não autoriza equiparar B_Q às chamadas do programa. Os dados agora mostram separação empírica também quando a política finita de busca e parada é contabilizada. A prova de um limite universal, a vantagem de tempo e o acesso QRAM eficiente continuam sendo questões diferentes.

## Reprodução e arquivos

```sh
.venv/bin/python -m experiments.compare_bbht_windows --output results/my_bbht_comparison
.venv/bin/python -m experiments.summarize_bbht_windows --input results/my_bbht_comparison
```
runs.csv: 840 expectativas por trajetória/configuração; aggregate.csv: médias e desvios entre sementes; paired_comparison.csv: efeito isolado do arredondamento; enumeration_grid.csv: exemplos individuais; fits.csv: regressões; validation.json: validação analítica e Monte Carlo; metadata.json: protocolo e hashes dos CSVs de entrada; sources/: cópias dos scripts do ensaio.

![Resultados](bbht_scaling.png)
