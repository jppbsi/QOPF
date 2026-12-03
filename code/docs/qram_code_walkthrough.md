# QRAM: o que o código executa e o que permanece abstrato

Este guia usa o código atual por coordenadas. Nenhuma matriz de distâncias é construída.

## 1. O conteúdo é memória clássica do simulador

Em `qopf/sparse_qram.py`, `IdealMemory.__init__` recebe `points` e `costs`. São arrays NumPy do host. `basis` contém inteiros que descrevem estados de base do registrador conjunto; as amplitudes são armazenadas separadamente.

O trecho central de `IdealMemory.read` é:

```python
addresses = (basis & ((1 << r.index_bits) - 1)).astype(np.intp)
valid = addresses < self.n
safe = np.minimum(addresses, self.n - 1)
r.xor(basis, np.where(valid, self.costs[safe], 0), r.cost)
for j, offset in enumerate(r.feature_offsets):
    r.xor(basis, np.where(valid, self.points[safe, j], 0), offset)
```

O primeiro passo extrai os endereços. As indexações `self.costs[safe]` e `self.points[safe,j]` consultam os arrays clássicos para os endereços representados. `r.xor` escreve esses valores nos bits dos rótulos de base destinados a custo e coordenadas. Esse procedimento calcula no computador clássico o efeito da operação ideal `|t,z> -> |t,z XOR M[t]>`; não opera sobre uma memória quântica física.

Duas chamadas com o mesmo conteúdo desfazem a leitura, pois XOR é autoinverso. Os contadores mantêm a distinção:

```python
self.read_calls += 1
self.branch_reads += len(basis)
```

Uma aplicação abstrata conta como uma consulta QRAM; sua simulação visita os estados de base armazenados. O backend C++ acelera o cálculo da distância, não esta leitura de memória.

## 2. A exportação Qiskit não implementa a memória

Em `SparseQRAMKernel.to_qiskit`, há:

```python
read = Gate('IDEAL_QRAM_XOR_READ', len(interface), [])
qc.append(read, interface)
```

Esse objeto declara uma operação com nome e quantidade de qubits. Ele não contém a implementação da leitura, nem os dados dos arrays como uma sequência de portas. O contexto de memória precisa ser fornecido a um simulador especializado; uma QPU precisaria de uma operação física compatível ou de uma decomposição concreta.

A propriedade `definition` é `None`. A ausência de decomposição, isoladamente, não torna qualquer porta impossível em hardware: portas nativas também podem dispensar uma definição em subportas. A diferença aqui é que os backends comuns não oferecem uma implementação física nativa de `IDEAL_QRAM_XOR_READ`.

Os demais blocos são construídos com operações explícitas, por exemplo `circuit.x(...)` e `circuit.mcx(...)`, em `qopf/reversible.py`. Um transpiler pode decompô-los para o dispositivo. Não pode inventar a implementação da memória declarada apenas pelo nome.

## 3. Exemplo executável

Na pasta de código, execute:

```sh
python -m experiments.explain_qram_boundary --qiskit
```

Sem `--qiskit`, o exemplo precisa apenas de NumPy. Com Qiskit, ele também inspeciona a instrução abstrata. Usa quatro coordenadas `0,1,2,3` e custos atuais `0,1,4,0` na rodada de fonte 3. Depois da leitura, o alvo 2 contém coordenada 2 e custo 4, mas distância ainda zero. A segunda leitura limpa os dados. O exemplo imprime duas consultas ideais e oito visitas clássicas aos estados, e verifica a inversão.

O pequeno experimento `run_feature_demo` oferece outro caminho: `load_words` constrói por portas controladas o carregamento concreto das características e custos. A distância continua sendo calculada no circuito. Esse circuito concreto é uma prova de conceito possível, cujo custo de carregamento deve ser contabilizado; não é uma implementação física da QRAM eficiente suposta pelo modelo de consultas.
