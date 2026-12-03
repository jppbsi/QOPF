# Escala estendida até 1.000.000 de nós

Foram incorporadas 30 trajetórias clássicas GPU completas de 1.000.000 de nós: três famílias, dez sementes por família, mesmo gerador e protótipos fornecidos. A grade agora tem oito tamanhos e 240 trajetórias observadas. As chamadas BBHT são expectativas calculadas a partir dos k_s, incluindo todas as tentativas e a política de parada; não são circuitos executados em QPU.

| Família | B_Q médio | Chamadas esperadas, λ=8/7 | N² / chamadas | U/N | Expoente B_Q | Expoente das chamadas |
|---|---:|---:|---:|---:|---:|---:|
| separated | 13,177,361,627 | 95,336,389,574 | 10.49 | 868.03 | 1.6987 | 1.6344 |
| overlapping | 11,404,681,822 | 90,757,995,445 | 11.02 | 845.94 | 1.6683 | 1.6275 |
| elongated | 13,205,779,766 | 94,066,109,172 | 10.63 | 1211.81 | 1.6781 | 1.6309 |

Os expoentes são regressões log–log descritivas sobre as oito médias por família, com igual peso por tamanho. Não constituem prova de limite assintótico. A curva principal conserva λ=8/7 para comparação com a figura anterior; o CSV também contém λ=6/5.
Os tempos da nova campanha são tempos de perfilamento clássico GPU/CPU, distintos da simulação de portas do QOPF. A campanha levou 11.548,06 segundos (3 h 12 min 28 s). As execuções individuais levaram 368,40–405,59 segundos (6,14–6,76 minutos). Não se ajusta uma curva de tempo combinando o perfilador antigo de CPU com o novo GPU.

## Conferências

As 30 trajetórias contêm uma permutação completa dos conquistadores. A soma dos k_s coincide com o total de atualizações por nó; B_Q foi recalculado. Os protótipos foram regenerados e conferidos. Para todos os predecessores, verificamos ordem de processamento, herança de rótulos e a identidade exata C(t)=max(C(P(t)),w(P(t),t)). São verificações estruturais; não refizemos a conquista inteira de um milhão em uma segunda implementação CPU.

## Reprodução

```sh
.venv/bin/python -m experiments.analyze_million_scaling --output results/my_scaling_to_million
```
Os dados brutos permanecem em results/one_million_30. runs.csv reúne 480 combinações trajetória/λ; aggregate.csv tem 48 grupos de dez sementes; fits.csv preserva ajustes até 100.000 e até 1.000.000. validation.json registra o protocolo e as conferências. Os dados de entrada originais não foram modificados.

![Escala até um milhão](scaling_pt.png)
