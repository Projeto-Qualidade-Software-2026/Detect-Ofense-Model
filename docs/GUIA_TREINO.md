# Guia de treino — de ponta a ponta

Este guia explica **o que foi feito, por que, e como você mesmo opera os treinos**.
Todos os números vêm de treinos reais deste projeto, feitos em 22/10/2026 em CPU (2 núcleos). No seu PC com a GTX 1660
os resultados devem ser praticamente iguais, só que mais rápidos.

---

## 1. O caminho do texto até a decisão

```
texto bruto ─▶ normalização ─▶ tokenização ─▶ modelo (pesos) ─▶ probabilidades ─▶ política ─▶ approved/review/blocked
```

| Etapa | O que faz | Por que existe |
|---|---|---|
| **Dados** (`data/build.py`) | junta HateBR + ToLD-Br num formato único | um dataset sozinho é pequeno e enviesado (só Instagram político, ou só Twitter) |
| **Rótulos** | define o que é "ofensivo" (ToLD-Br: ≥ 2 de 3 anotadores) | o modelo aprende *a definição que você der*. Rótulo ruim = modelo ruim |
| **Split 80/10/10** | treino / validação / teste | treino = estudar, validação = simulado para ajustar, teste = prova final que ninguém viu |
| **Normalização** (`text.py`) | minúsculas, `@user`, `<url>`, "kkkkkk" → "kkk" | menos variação inútil; é aplicada igual no treino e na API |
| **Tokenização** | texto → números (palavras ou subpalavras) | modelo só entende números |
| **Modelo** | transforma os números em uma probabilidade | é aqui que vivem os **pesos** |
| **Perda (loss)** | mede o quanto o modelo errou em cada exemplo | é o sinal que diz para onde ajustar os pesos |
| **Otimizador** | ajusta os pesos para diminuir a perda | é o "aprendizado" propriamente dito |
| **Avaliação** | F1, AUC, precisão, recall, por fonte e categoria | saber se melhorou de verdade e onde erra |
| **Política** (`policy.yaml`) | probabilidade → status | regra de negócio fora do modelo: muda sem retreinar |

---

## 2. O que são os pesos

### 2.1 A ideia

Um modelo é uma fórmula com milhares ou milhões de números ajustáveis. Esses números são os **pesos**
(ou parâmetros). O modelo não "sabe" nada além deles: **os pesos são o conhecimento do modelo**.

No baseline (regressão logística) é bem visível. Cada palavra ou pedaço de palavra tem **um** peso:

```
score = viés + (peso_palavra1 × presença_palavra1) + (peso_palavra2 × presença_palavra2) + ...
probabilidade = sigmoide(score)        # espreme qualquer número para 0..1
```

- **peso positivo**: a palavra empurra para "ofensivo"
- **peso negativo**: empurra para "não ofensivo"
- **|peso| grande**: a palavra tem muita influência; **perto de zero**: quase não importa

Pesos reais do nosso baseline (`python scripts/inspect_weights.py --words-only`):

| Empurram para ofensivo | | Empurram para não ofensivo | |
|---|---|---|---|
| `cu` | +7,17 | `puta merda` | −3,05 |
| `verme` | +3,54 | `sou` | −3,05 |
| `de merda` | +3,25 | `eu` | −2,52 |
| `putinha` | +2,97 | `pena que` | −2,35 |
| `cadeia` | +3,09 | `casa` | −2,17 |
| `esse` | +3,00 | `dia` | −2,32 |

Olhar os pesos ensina muito:
- `puta merda` ficou **negativo**: o modelo aprendeu que é interjeição ("puta merda, que frio"), não ataque.
  Isso é bom e mostra por que olhamos **bigramas**, não só palavras soltas.
- `eu` e `sou` são negativos: frases sobre si mesmo raramente atacam alguém.
- `cadeia` e `esse` positivos são **correlações espúrias**. O HateBR é de comentários sobre políticos,
  onde "esse aí tem que ir pra cadeia" é comum. O modelo aprendeu um viés do dataset, não ofensa.
  Isso só se corrige com **dados mais variados**.
- Na categoria racismo apareceram `branco` e `ahahah` com peso alto: com só ~100 exemplos de racismo,
  o modelo agarra qualquer coincidência. Pouco dado gera pesos estranhos.

A rede neural tem **2,98 milhões** de pesos, e o transformer ~7 milhões. A lógica é a mesma, mas eles
não são legíveis um a um. Por isso o baseline é ótimo para aprender.

### 2.2 Como os pesos são determinados (você não escolhe um por um)

Os pesos começam **aleatórios** e são ajustados por **descida do gradiente**, repetindo:

1. **Forward**: o modelo prevê um lote de 64 textos com os pesos atuais.
2. **Perda**: compara previsão com o rótulo. Errar com confiança custa caro (entropia cruzada).
3. **Gradiente** (*backpropagation*): calcula, para **cada peso**, em que direção mexer para a perda cair.
4. **Atualização**: `peso = peso − learning_rate × gradiente`.

Uma passada por todos os 22 mil textos de treino é uma **época**. Treinamos várias.

O que **você** decide são os **hiperparâmetros**, ou seja, as condições do aprendizado:

| Hiperparâmetro | Onde | Efeito |
|---|---|---|
| tamanho do modelo (`embed_dim`, `hidden_dim`, `n_layers`) | configs | mais capacidade de aprender padrões e de decorar |
| `lr` (learning rate) | `train.lr` | tamanho do passo. Alto demais oscila/diverge, baixo demais não sai do lugar |
| `epochs` / `patience` | `train` | quanto tempo estuda / quando parar |
| `dropout` | `params` | desliga neurônios aleatórios no treino e impede depender de um só caminho |
| `weight_decay` / `C` | `train` / baseline | **regularização**: puxa os pesos para perto de zero |

### 2.3 "Peso maior ou menor" — os três sentidos da palavra

**(a) Pesos do modelo — magnitude e regularização.**
Pesos grandes deixam o modelo confiante e sensível a detalhes. Se forem grandes demais, ele "decora"
casos específicos. A regularização controla isso. No baseline, quem manda é o `C`
(**C pequeno = pesos pequenos**). Experimento real (`python scripts/sweep_baseline.py`):

| C | F1 treino | F1 validação | gap | \|peso\| médio | diagnóstico |
|---|---|---|---|---|---|
| 0,01 | 0,646 | 0,642 | 0,005 | 0,003 | **underfitting**: pesos travados perto de 0 |
| 0,1 | 0,719 | 0,683 | 0,036 | 0,023 | ainda simples demais |
| **0,5** | 0,807 | **0,699** | 0,108 | 0,073 | **melhor validação** ✅ |
| 4 | 0,944 | 0,691 | 0,253 | 0,250 | começa a decorar (era o valor original!) |
| 30 | 0,992 | 0,669 | 0,323 | 0,555 | **overfitting** |
| 300 | 0,986 | 0,649 | 0,337 | 1,006 | overfitting forte |

Repare: conforme os pesos crescem, o treino vai a ~99% e a **validação piora**. Por isso mudei o `C`
do baseline de 4 para 0,5.

**(b) Peso de classe — quem importa mais errar.**
Só ~27% dos textos são ofensivos. Sem compensação, o modelo descobre que chutar "não ofensivo"
quase sempre dá certo. O peso de classe faz errar um ofensivo **custar mais** na perda (C = 4):

| class_weight | precisão | recall | F1 | Tradução |
|---|---|---|---|---|
| nenhum | **0,780** | 0,571 | 0,659 | quando acusa, geralmente acerta, mas **deixa passar 43%** das ofensas |
| balanced (~2,7× para ofensivo) | 0,675 | 0,708 | **0,691** | equilíbrio |
| 4× para ofensivo | 0,652 | **0,728** | 0,688 | pega mais ofensas, mas acusa mais inocentes |

- **Precisão**: dos que o modelo marcou como ofensivos, quantos eram mesmo.
- **Recall**: dos ofensivos que existiam, quantos o modelo pegou.

Aumentar o peso da classe ofensiva **troca precisão por recall**. A escolha é de produto: para
moderação, deixar ofensa passar costuma ser pior, então recall pesa mais. Nas redes neurais isso
é o `pos_weight` (calculado sozinho como √(negativos/positivos) em `torch_common.py`).

> A **política** (`policy.yaml`) faz a mesma troca sem retreinar: baixar `review_at` = mais recall.

**(c) Peso de tarefa — `category_loss_weight`.**
A rede aprende duas coisas ao mesmo tempo: ofensivo (sim/não) e categorias. A perda total é
`perda_ofensivo + 0,5 × perda_categorias`. Peso maior faz o modelo se dedicar mais às categorias,
o que pode ajudar racismo/homofobia mas roubar atenção do rótulo principal. Comece em 0,5.

---

## 3. Por que começar com aprendizado supervisionado

| Tipo | Como aprende | Serve para começar? |
|---|---|---|
| **Supervisionado** | exemplos com resposta certa (texto → ofensivo sim/não) | ✅ **Sim.** Você define *exatamente* o que é ofensa e consegue **medir** acerto |
| **Não supervisionado** | acha padrões sem resposta (agrupa textos parecidos) | ❌ Ele agrupa por **assunto** (futebol, política), não por ofensa. Não sabe o que você quer |
| **Autossupervisionado** | cria a própria tarefa a partir do texto (adivinhar palavra escondida) | ⚠️ Ensina **a língua**, não a tarefa. É um **complemento** (é o pré-treino do transformer) |
| **Reforço** | age, recebe recompensa/punição, tenta de novo | ❌ Precisa de um ambiente com ações e recompensas. Em classificação a "recompensa" seria o próprio rótulo, então vira supervisionado com passos extras e instabilidade |

O motivo de fundo: **a tarefa precisa de uma definição e de uma régua.** "Ofensivo" é um conceito
humano, cultural, que muda de lugar para lugar. A única forma de passar essa definição para o modelo
é mostrar exemplos rotulados. E sem rótulos você não tem conjunto de teste, ou seja, não sabe se melhorou.

Por isso o supervisionado vem primeiro e **continua sendo a base**. Os outros entram como apoio.

---

## 4. Quando trazer os outros tipos

Não é uma troca, e sim uma **adição**. Cada um entra quando aparece o problema que ele resolve:

| Sinal que você observa | O que adicionar | Como, neste projeto |
|---|---|---|
| Poucos rótulos, mas muito texto bruto disponível; o modelo erra gíria e contexto | **Autossupervisionado** (pré-treino MLM) | `.txt` em `data/corpus/` + `scripts/pretrain.py` → transformer |
| Fonte de dados nova e você não sabe o que tem nela; quer achar gírias e padrões novos | **Não supervisionado** (clustering, busca de similares) | agrupar textos, olhar os grupos e **rotular** os interessantes. Ele alimenta o supervisionado |
| Modelo já bom (AUC > 0,9) e muito texto do seu domínio sem rótulo | **Semi-supervisionado** (*pseudo-rótulos*) | o modelo rotula o que tem certeza (score < 0,05 ou > 0,95), você revisa uma amostra e treina de novo |
| Sistema em produção com moderadores corrigindo decisões | **Feedback humano** (*active learning*) | o PHP grava `review → aprovado/bloqueado`; esses viram rótulos novos. É o "reforço" que faz sentido aqui |
| Modelo que **toma ações** em sequência e recebe resultado (o seu projeto 2, de decisão) | **Reforço** (ex.: *bandits*) | o modelo escolhe uma opção para o cliente; aceite/recusa vira recompensa |

Para o detector de ofensas, a ordem natural é:
**supervisionado → + autossupervisionado (corpus) → + feedback humano em produção.**
Reforço "de verdade" fica para o modelo de decisão.

---

## 5. Underfitting e overfitting

### 5.1 O que são

- **Underfitting (aprender de menos)**: o modelo é simples demais ou estudou pouco. Vai mal **até no
  treino**. É o aluno que não estudou.
- **Overfitting (aprender demais / decorar)**: o modelo decora os exemplos de treino, inclusive o ruído,
  e vai mal em texto novo. É o aluno que decorou o gabarito da lista e trava na prova.

### 5.2 Como detectar: compare treino com validação

Todo treino da rede agora mede **treino e validação a cada época** e gera
`reports/<modelo>_<versao>_curvas.png`, além de um diagnóstico automático.

| Situação | F1 treino | F1 validação | Loss de validação |
|---|---|---|---|
| Underfitting | baixo | baixo, ≈ treino | alta e estável |
| Equilibrado | alto | alto, um pouco abaixo | cai e estabiliza |
| Overfitting | ~1,0 | parou de subir ou caiu | **volta a subir** |

A **loss de validação subindo** é o sinal mais confiável: o modelo está ficando confiante e errado
em texto novo.

#### Experimento 1 — Underfitting forçado (`configs/experiments/neural_underfit.yaml`)
Rede minúscula (embedding 8, camada oculta 4), 3 épocas e learning rate baixo.

![underfitting](img/curvas_underfit.png)

| época | F1 treino | F1 validação | AUC validação |
|---|---|---|---|
| 1 | 0,00 | 0,00 | 0,45 |
| 3 | 0,00 | 0,00 | 0,46 |

O modelo não aprendeu **nada**. AUC 0,5 é o mesmo que jogar moeda, e ele responde "não ofensivo"
para tudo. Treino e validação são igualmente ruins: esse é o retrato do underfitting.
Pior ainda, a política mandou **100% dos textos para `review`**. Um modelo sem capacidade não serve
nem como filtro.

#### Experimento 2 — Configuração oficial (`configs/neural.yaml`)

![oficial](img/curvas_neural_oficial.png)

| época | F1 treino | F1 validação | loss validação | |
|---|---|---|---|---|
| 1 | 0,627 | 0,565 | 0,432 | aprendendo |
| 2 | 0,764 | 0,661 | 0,414 | aprendendo |
| 3 | 0,823 | 0,658 | **0,396** | menor loss de validação |
| 4 | 0,867 | **0,674** | 0,427 | **melhor F1 → pesos salvos** |
| 5 | 0,918 | 0,661 | 0,443 | começou a decorar |
| 6 | 0,938 | 0,662 | 0,466 | |
| 7 | 0,948 | 0,668 | 0,526 | early stopping parou aqui |

Depois da época 3–4, o treino continua subindo (0,87 → 0,95), mas a validação estaciona e a
loss de validação sobe. O **early stopping** viu 3 épocas sem melhora, parou e **restaurou os pesos da
época 4**. Sem ele, o modelo final seria o da época 7, mais "decorado".

#### Experimento 3 — Overfitting forçado (`configs/experiments/neural_overfit.yaml`)
Sem dropout, sem weight decay, learning rate maior, early stopping desligado, 12 épocas.

![overfitting](img/curvas_overfit.png)

| época | F1 treino | F1 validação | loss validação |
|---|---|---|---|
| 1 | 0,737 | 0,628 | 0,420 |
| 3 | 0,956 | 0,629 | 0,663 |
| 5 | **0,999** | 0,607 | 1,026 |
| 12 | **1,000** | 0,611 | **1,241** |

Acerto de **100% no treino** e validação **pior** que a da configuração oficial: o modelo decorou os
22 mil textos. A loss de validação **triplicou** (0,42 → 1,24) enquanto o F1 caiu pouco. Isso quer dizer
que o modelo ficou **confiante demais nos erros**, dando 99% de certeza para coisas que erra.

Consequência prática, medida pela política no teste (mesmo salvando os pesos da melhor época, a 3):

| | limpo bloqueado injustamente | ofensivo aprovado |
|---|---|---|
| baseline (C = 0,5) | **4,1%** | 11,0% |
| neural oficial | 8,1% | 14,2% |
| neural overfit | **18,9%** | 13,5% |

**Modelo que decora bloqueia gente inocente.** Para moderação, isso é o pior tipo de erro, porque
o usuário sente na hora.


### 5.3 Como corrigir

| Underfitting → dar mais capacidade | Overfitting → conter a decoreba |
|---|---|
| modelo maior (`hidden_dim`, `embed_dim`, `n_layers`) | **mais dados** (o remédio mais forte de todos) |
| mais épocas / `lr` adequado | **early stopping** (já ligado: `patience`) |
| menos regularização (`C` maior, menos dropout) | dropout, `weight_decay`, `C` menor |
| features melhores (n-gramas de caracteres, subpalavras) | modelo menor |
| conferir se os rótulos fazem sentido | *data augmentation* (variações: "p0rr4", "vtnc") |

### 5.4 Overfitting silencioso: no conjunto de teste

Se você ajusta configs olhando o resultado do **teste** várias vezes, acaba escolhendo o que funciona
naquele teste específico, e o número fica otimista. Regra do projeto:
- ajuste tudo olhando a **validação** (o sweep, o limiar e o early stopping usam validação);
- o **teste** é só para o relatório final;
- quando trocar muita coisa, crie um teste novo com dados do seu domínio.

---

## 6. O que eu fiz como operador e o que descobri

1. **Sweep de regularização do baseline**: o `C = 4` original decorava o treino (gap de 0,25).
   Mudei para `C = 0,5`. Resultado no teste: **F1 0,668 → 0,687**, recall 0,685 → 0,737,
   AUC 0,866 → 0,871. A taxa de "ofensivo aprovado" pela política caiu de 14,0% → 11,0%.
2. **Análise de erros** (`python scripts/error_analysis.py --model baseline`). Na validação foram
   194 ofensivos que passaram e 284 limpos marcados. Olhando os casos, apareceu algo importante:
   **boa parte dos "erros" é discordância de definição, não burrice do modelo.**
   - "Ofensivos que passaram": `pqp que frio`, `porra eu sou barman`, `to viciado porra`.
     O ToLD-Br marca **palavrão sem alvo** como ofensivo (categoria *obscene*).
   - "Limpos marcados": `um verdadeiro idiota`, `bandido, vagabundo condenado`. Esses **são** ofensivos,
     mas só 1 de 3 anotadores marcou, então pelo nosso critério (≥ 2) viraram "limpos".
   - Conclusão: o teto do modelo está sendo limitado pelo **ruído e pela definição dos rótulos**.
     Mais épocas ou modelo maior não resolvem isso; **rótulos melhores** resolvem.
3. **Teste de definição**: tirei `obscene` da definição de ofensivo. O AUC no ToLD-Br subiu
   (0,81 → 0,86) porque o conceito ficou mais limpo, mas o F1 caiu (sobraram menos positivos).
   Deixei como opção em `configs/data.yaml` (`offensive_categories`), porque é **decisão sua**:
   palavrão solto deve ser moderado no seu sistema?

4. **Rede neural x baseline**: no teste, a rede neural ficou com F1 **0,680** (AUC 0,867), e o
   baseline regularizado com F1 **0,687** (AUC 0,871). **Empate técnico**, com o modelo bem mais simples
   e mais rápido levemente na frente. Isso é comum com ~22 mil exemplos: a rede tem 3 milhões de pesos
   e decora rápido (melhor época = 4). Para ela passar à frente precisa de **mais dados** ou
   **mais regularização**. O segundo eu já deixei pronto para testar na sua GPU
   (`configs/experiments/neural_regularizada.yaml`: dropout 0,5, weight_decay 0,01, lr menor).
5. **O baseline fica como modelo de produção por enquanto.** É o melhor F1, o que menos bloqueia inocente
   (4,1%) e responde em 0,13 ms por texto. Para usar: `DETECT_MODEL=baseline` no `.env`.


---

## 7. Como operar daqui para frente

```powershell
# treinar e ver o diagnóstico + curvas
python scripts/train.py --config configs/neural.yaml --device cuda
start reports\           # abra o *_curvas.png

# entender o baseline
python scripts/inspect_weights.py --words-only
python scripts/sweep_baseline.py

# ver onde erra e gerar fila para rotular
python scripts/error_analysis.py --model neural

# comparar tudo
python scripts/compare.py

# experimentos didáticos de under/overfitting
python scripts/train.py --config configs/experiments/neural_underfit.yaml
python scripts/train.py --config configs/experiments/neural_overfit.yaml --device cuda
```

**Ciclo de melhoria** (repita):
1. treinar → 2. olhar diagnóstico e curvas → 3. análise de erros →
4. decidir: é problema de **modelo** (under/overfitting) ou de **dados** (rótulo, falta de exemplo)? →
5. corrigir **uma coisa por vez** → 6. comparar na validação.

Mudar várias coisas ao mesmo tempo impede saber o que funcionou.

**Prioridades agora:**
1. Decidir a definição de ofensivo (com ou sem palavrão solto).
2. Montar um teste de 300–500 textos do **seu domínio** (TPost), rotulados por você.
3. Revisar a fila `duvida` do CSV de erros e corrigir rótulos ruins.
4. Corpus de português para o pré-treino do transformer.

---

## 8. Como vamos operar: dia e noite

**De dia (você roda, eu analiso):**
1. Você roda `powershell -ExecutionPolicy Bypass -File .\treinar.ps1 -Config <config>`.
2. Me avisa no chat. Eu leio `reports\` e `logs\` direto da pasta, explico o resultado e ajusto as configs.
3. Repetimos.

**De noite (fila + eu acompanhando):**
1. Antes de dormir, você roda `powershell -ExecutionPolicy Bypass -File .\fila_noite.ps1`
   e me avisa no chat, com o app do Claude aberto.
2. A fila executa `configs\fila.txt` em ordem, sem deixar o PC dormir, e **relê o arquivo antes de cada
   tarefa**. Então eu posso olhar cada resultado e adicionar o próximo experimento sem parar nada.
3. Se travar ou der erro, eu uso o controle de tela para ver o que aconteceu e retomar
   (o que já deu certo não roda de novo).
4. De manhã: `logs\comparacao_final.txt` + meu resumo no chat.

---

## 9. A mudança para 4 rótulos (out/2026)

O modelo deixou de responder só "ofensivo sim/não" e passou a escolher **um entre 4 rótulos**:
`NAO_OFENSIVO`, `OFENSIVO`, `DISCURSO_ODIO`, `SENSIVEL`. Dados: `data/moderacao/` (~72 mil textos de
treino, 6 fontes). O que mudou por dentro, e por quê:

### 9.1 A saída: de 1 número para 4 (softmax)

Antes a cabeça final tinha **1 neurônio** + sigmoid: "probabilidade de ofensivo". Agora tem
**4 neurônios** + **softmax**: as 4 probabilidades somam 1 e o rótulo é o maior. No baseline é a
mesma ideia: uma regressão logística multiclasse, com **um vetor de pesos por rótulo**
(`python scripts/inspect_weights.py --target DISCURSO_ODIO` mostra o que empurra para ódio).

As **categorias** continuam com sigmoid (cada uma de 0 a 1, independentes), porque um texto pode
ser racismo **e** insulto ao mesmo tempo. Rótulo = "qual é o problema principal"; categoria = "detalhes".

A API continua devolvendo `offensive_score`, agora = 1 − P(NAO_OFENSIVO): "chance de ter algum problema".

### 9.2 Peso de classe: por que "raiz" e por que um teto

Os rótulos são muito desbalanceados (no treino: ~43 mil limpos, ~19 mil ódio, ~10 mil ofensivos,
**57** sensíveis — 19 frases repetidas 3x). Se todo erro pesar igual, o modelo aprende que
"nunca dizer SENSIVEL" quase nunca custa nada.

- `balanced` dá a cada classe o mesmo peso total: o SENSIVEL pesaria **~300x** um texto limpo.
  O modelo passaria a ver SENSIVEL em todo lugar (bloqueio injusto em massa).
- `sqrt` (padrão) usa a raiz disso, e `class_weight_cap: 10` limita: nenhuma classe pesa mais que 10x
  a mais comum. É o meio-termo — classe rara é ouvida, mas não grita.

**Peso de classe não cria conhecimento.** Com 19 frases o modelo não aprende "o que é SENSIVEL",
no máximo decora aquelas frases. A solução real é **mais exemplos** (ver `data/moderacao/RELATORIO.md`).

### 9.3 A métrica: macro-F1 (e por que ignora o SENSIVEL por enquanto)

Com 4 rótulos, "F1" vira **macro-F1**: calcula o F1 de cada rótulo e tira a média simples. Diferente da
acurácia, ele não deixa a classe grande (limpo) esconder o fracasso nas pequenas.

Mas na validação há **3** textos SENSIVEL. Acertar 1 a mais muda o F1 dele de 0 para 0,5 e sacode a
média inteira — o early stopping escolheria a "melhor época" por sorte. Por isso o macro-F1 usado no
treino **ignora rótulos com menos de 20 exemplos** no conjunto. O relatório traz os dois
(`macro_f1` e `macro_f1_todos_rotulos`) e marca o SENSIVEL como "não confie".

### 9.4 O número honesto: sem sintéticos

O ToxSyn é texto escrito por IA: limpo, sem gíria, sem ironia. O modelo acerta ~97% dele. Como ele é
40% do dataset, **infla a média**. Todo relatório agora mostra também o macro-F1 **só com dados reais**
— é esse que diz como o modelo vai no TPost.

Primeiro resultado (baseline, teste):

| | macro-F1 | acurácia |
|---|---:|---:|
| tudo | 0,776 | 0,836 |
| **só dados reais** | **0,624** | **0,750** |
| só ToxSyn (sintético) | 0,964 | 0,964 |
| OLID-BR (real, o mais difícil) | 0,482 | 0,606 |

| rótulo | F1 | onde mais erra |
|---|---:|---|
| NAO_OFENSIVO | 0,891 | 354 viram OFENSIVO |
| OFENSIVO | 0,606 | 363 viram NAO_OFENSIVO (palavrão sem alvo de novo) |
| DISCURSO_ODIO | 0,829 | 283 viram NAO_OFENSIVO |
| SENSIVEL | 0,000 | 2 exemplos no teste, ambos errados |

Leitura: a fronteira **OFENSIVO x NAO_OFENSIVO** continua sendo o problema (é a mais subjetiva, e cada
fonte tem uma definição diferente). Já **ódio x ofensivo** o modelo separa razoavelmente.

**Um atalho que a análise de erros pegou.** Na primeira rodada o macro-F1 era 0,796. Olhando os erros,
apareceu `USER USER USER que só fala USER` marcado como ofensivo com 99% de certeza. O OLID-BR anonimiza
menções como `USER` (as outras fontes usam `@user`), e 85% do OLID-BR é ofensivo — o modelo aprendeu
"tem USER = ofensivo". Padronizei para `@user` no `build_moderacao.py` e retreinei: o macro-F1 geral
**caiu** para 0,776, mas o AUC no OLID-BR **subiu** (0,68 → 0,72). Número menor, modelo melhor: o de
antes era inflado por um atalho que não existe no mundo real. **Sempre olhe os erros, não só a média.**

### 9.5 Política: a troca entre "escapar" e "bloquear inocente"

Limiar escolhido na **validação** (nunca no teste). Cada linha é uma configuração testada
(a linha "atual" já é do modelo retreinado; as outras são da 1ª rodada, mesma ordem de grandeza):

| configuração | problemático aprovado | limpo bloqueado | limpo para revisão |
|---|---:|---:|---:|
| bloqueia por categoria (0,8) | 10,9% | 5,7% | — |
| categoria só revisa (0,4) | 10,4% | 1,3% | 27% |
| **categoria só revisa (0,6) — atual** | **11,3%** | **1,0%** | **23%** |
| categoria só revisa (0,8) | 12,1% | 1,3% | 17% |
| atual, sem a regra geral `offensive` | 13,7% | 1,3% | 20% |

Não existe configuração que melhore tudo: menos revisão humana = mais coisa escapando. **Quem decide é
você**, pelo custo de cada erro no seu produto. Mexer em `configs/policy.yaml` não exige retreinar.

Sweep do baseline nos dados novos (`scripts/sweep_baseline.py`): `C = 0,5` continua o melhor ponto
(0,2 empata, 8 já decora: gap de 0,22), e `class_weight: sqrt` ganha de `none` e de `balanced`
principalmente no OFENSIVO (F1 0,61 → 0,64 na validação).

### 9.6 Como rodar

Igual antes — os configs já apontam para o dataset novo (`data: configs/data_moderacao.yaml`):

```powershell
powershell -ExecutionPolicy Bypass -File .\treinar.ps1 -Config configs\baseline.yaml -Device cpu
powershell -ExecutionPolicy Bypass -File .\fila_noite.ps1     # fila completa (configs\fila.txt)
python scripts/compare.py                                     # coluna "macro-F1 real" é a principal
python scripts/error_analysis.py --model baseline --only OFENSIVO
```

Os modelos antigos (binários) não carregam mais na API: retreine. Para voltar ao binário
HateBR + ToLD-Br, ponha `data: configs/data.yaml` no config do modelo.

## 10. Dataset v3: limpeza de ruído e mais dados (23/out/2026)

### 10.1 Correção de ruído (`data/correcoes/ruido_oof_v2.csv`)

1. Um baseline treinado com validação cruzada de 5 dobras (cada texto previsto por um modelo que
   **não** o viu) marcou **5.828 suspeitos** em treino+val: textos em que o modelo discorda com
   confiança do rótulo. Só dados reais; as frases manuais e as 700 já revisadas ficaram de fora.
2. Os 5.828 foram relidos um a um com os critérios da planilha `revisao_ofensivo_01.xlsx`
   (palavrão sem alvo = NAO; crítica sem xingamento = NAO; xingamento com alvo = OFENSIVO;
   ataque por grupo protegido = DISCURSO_ODIO; sexo explícito / violência descrita / ideação suicida = SENSIVEL).
3. Resultado: **3.024 rótulos corrigidos** (48 descartados). O grosso: DISCURSO_ODIO → NAO (1.120)
   e DISCURSO_ODIO → OFENSIVO (810) — o TuPyE e o OLID chamam de "ódio" muito xingamento genérico
   e até frase neutra que só cita um grupo.

Aplicado **só em treino/validação** (`--correcoes`). O teste oficial é o mesmo do v2 (md5 igual),
para não avaliar o modelo pela mesma régua que gerou as correções.

### 10.2 A régua honesta: `data/avaliacao/teste_limpo.csv`

Problema: se o teste tem o mesmo ruído do treino antigo, um modelo que aprende a regra certa **piora**
no teste oficial. Foi o que aconteceu: o baseline com ruído corrigido caiu de 0,796 para 0,791 de
acurácia real no teste oficial.

Para medir de verdade, 513 textos reais do teste (estratificados por rótulo) foram relidos **às cegas**
(sem ver o rótulo original nem a previsão de modelo). Só 56% concordam com o rótulo herdado; dos 160
"DISCURSO_ODIO", só 13 são ódio pela regra do projeto (88 são NAO, 56 OFENSIVO). Nessa amostra:

| modelo | macro-F1 limpo | acurácia limpa | limpo marcado como problema |
|---|---:|---:|---:|
| baseline v2 | 0,531 | 0,643 | 29,3% |
| baseline v2 + correção de ruído | **0,553** | **0,688** | **24,4%** |

`python scripts/avalia_limpo.py` roda essa comparação para todos os modelos (a fila da noite já
chama no fim). ⚠️ A amostra tem só 15 DISCURSO_ODIO "de verdade": o F1 dessa classe ali é muito instável.
Vale você revisar essa planilha também — é a régua que decide qual modelo vai para a API.

### 10.3 Mais dados (`--extra`, só no treino)

| arquivo | o que é | textos |
|---|---|---:|
| `data/corpus/tweets_pt.txt` | 760 mil tweets PT-BR **sem rótulo**, para o pré-treino MLM do transformer | 759.418 |
| `data/extra/sintetico_regras.csv` | frases escritas à mão + variações de gíria/typo: SENSIVEL e casos de fronteira (`sintetico=1`) | 865 |
| `data/extra/tweets_revisado.csv` | tweets que o modelo achou SENSIVEL, relidos (59 SENSIVEL + 23 NAO "difíceis") | 82 |
| `data/extra_pseudo/pseudo_tweets_nao.csv` | tweets com P(NAO) ≥ 0,95 pelo baseline limpo, rotulados NAO | 210.000 |

Por que os pseudo-rótulos são só NAO: numa amostra conferida à mão, os tweets que o modelo marcou
como OFENSIVO com confiança ≥ 0,7 estavam certos ~30% das vezes e DISCURSO_ODIO ~5% — usar isso
seria colocar ruído novo. Os NAO com P ≥ 0,95 estavam 40/40 certos.

Fonte dos tweets: `ricardo-filho/tweets_pt_sentiment_analysis` (Hugging Face, tweets de 2018).
**Licença não declarada** — ok para estudo; confirme antes de uso comercial. `scripts/build_corpus.py`
baixa e limpa; tudo que já está no dataset rotulado (inclusive o teste) é removido do corpus.

Dois datasets para comparar: **v3** (~90 mil, sem os pseudo) e **v3p** (~300 mil, com os pseudo).
Hipótese a testar: o volume ajuda as redes neurais e reduz o "limpo marcado como problema", mas pode
aumentar o que escapa, porque o treino fica 91% NAO.

```powershell
python scripts/build_moderacao.py --offline --out data/moderacao_v3  --reclassificacao data/reclassificacao --correcoes data/correcoes --extra data/extra
python scripts/build_moderacao.py --offline --out data/moderacao_v3p --reclassificacao data/reclassificacao --correcoes data/correcoes --extra data/extra data/extra_pseudo
python scripts/build_corpus.py      # corpus do pré-treino
```

Na fila, `pretrain:configs\v3\transformer.yaml` faz o pré-treino com aquele config (saída em
`artifacts/transformer/_pretrained_tweets`, sem apagar o antigo).

## 11. Dataset v4: mais exemplos positivos reais + treino 50/50 (23/out/2026)

O problema visto no v3/v3p: o treino tinha muito exemplo do que **não** é ofensivo e pouco do que **é**.
O v4 ataca isso de dois jeitos:

1. **Positivos reais revisados à mão** (entram só no treino):

| arquivo | fonte | licença | textos | rótulos após revisão |
|---|---|---|---:|---|
| `data/extra/ofensabr_revisado.csv` | OfensaBR-10k (só os marcados OFFENSIVE, que vêm de um classificador automático) | MIT | 4.983 | OFE 2.838 · NAO 2.072 · ODIO 63 · SENS 10 |
| `data/extra/lacafe55chan_revisado.csv` | LaCAfe hatespeech-br, posts do 55chan /pol/ (≤280 caracteres) | não declarada (uso acadêmico, citar os autores) | 1.273 | NAO 680 · OFE 306 · ODIO 164 · SENS 123 |

   Regras da revisão: generalização misógina ("depósito de porra", "merdalher"), antissemitismo, racismo
   e insulto homofóbico = DISCURSO_ODIO; insulto com alvo = OFENSIVO; sexo explícito, ideação suicida
   ("churrasco"), violência = SENSIVEL; palavrão sem alvo e dúvida de saúde sexual = NAO_OFENSIVO.
   **Qualquer coisa que sexualize menor foi descartada** (não entra no dataset).
   As listas de palavrões (kyriosdata/palavrao, Apache-2.0; bad-words-brasil, ISC) ficaram só como
   apoio para achar candidatos — não viraram exemplos.
   Puladas: `manueltonneau/portuguese-hate-speech-superset` (HF, exige login) e o Kaggle hrmello (exige login).

2. **Treino balanceado** com `--balancear 0.5`: NAO_OFENSIVO do treino é cortado até virar 50%.
   O NAO "difícil" (manual, sintético, revisados) é mantido; o corte cai sobre NAO comum das fontes
   originais. Val e teste **não** são balanceados (o teste é o mesmo desde o v2, md5 9f56c0b1…).
   Peso de classe continua `sqrt`, mas com teto 5 (com o treino já 50/50, peso alto demais vira falso positivo).

```powershell
python scripts/build_moderacao.py --offline --out data/moderacao_v4 --reclassificacao data/reclassificacao --correcoes data/correcoes --extra data/extra --balancear 0.5
```

Treino v4: 56.524 textos (NAO 28.244 · ODIO 16.982 · OFE 10.309 · SENS 989).

Baseline v4 (CPU, ~2 min), comparado na régua limpa:

| modelo | macro-F1 limpo | problema escapou | limpo marcado |
|---|---:|---:|---:|
| baseline v4 | **0.578** | **16,8%** | 36,6% |
| baseline v3p | 0.576 | 19,5% | 32,1% |
| baseline v3 | 0.561 | 28,2% | 25,1% |

Ou seja: deixa passar bem menos coisa ruim, ao custo de marcar mais texto limpo (vai para "revisão",
não bloqueio: no teste oficial o limpo **bloqueado** ficou em 1,3%). Testei também sem peso de classe:
piorou (macro-F1 0.528, escapou 25,5%).

Atenção: boa parte dos 17 mil DISCURSO_ODIO do treino vem das fontes originais e é ruído (na amostra
relida, só 13 de 160 eram ódio pela nossa regra). É o próximo alvo de limpeza.

## 12. Dataset v5 e professor BERTimbau (23/out/2026, tarde)

Meta: **macro-F1 ≥ 0,70 na régua limpa**. O gargalo era o DISCURSO_ODIO (F1 0,07–0,21): o treino ensinava errado.

### 12.1 O que mudou nos dados

| mudança | arquivo | efeito |
|---|---|---|
| DISCURSO_ODIO do treino relido à mão (TuPyE, Fortuna, OLID, OffComBR) | `data/correcoes/z_odio_manual_v5.csv` | 3.395 textos: só 636 eram ódio pela regra (OFE 1.922 · NAO 740 · SENS 95) |
| Validação limpa | `data/avaliacao/val_limpo.csv` + `--val-limpo` | 1.053 textos relidos + 400 do ToxSyn. A melhor época passa a ser escolhida pela regra do projeto |
| ToxSyn limitado no treino | `--max-toxsyn 3000` | o sintético era ~94% do ódio do treino; o modelo aprendia "texto formal sobre grupo = ódio" |
| Régua limpa maior | `data/avaliacao/teste_limpo_v2.csv` | 1.753 textos (127 ódio, 154 sensível). Inclui 297 posts longos do 55chan que **nunca** entraram no treino |

Regra usada na releitura (a mesma de antes): ódio = ataque/generalização contra **grupo** (gênero, raça, orientação,
religião, origem) ou xingamento com ofensa de grupo ("viadinho", "macaco", "sapatão" como insulto); insulto a uma
pessoa = OFENSIVO; sexo explícito, ideação suicida, violência gráfica = SENSIVEL; palavrão sem alvo = NAO_OFENSIVO.
Qualquer coisa que sexualize menor foi descartada.

```powershell
python scripts/build_moderacao.py --offline --out data/moderacao_v5 --reclassificacao data/reclassificacao --correcoes data/correcoes --val-limpo data/avaliacao/val_limpo.csv --extra data/extra --max-toxsyn 3000 --balancear 0.5
```

Baseline na régua nova (1.753 textos): v3 0,487 → v4 0,558 → **v5 0,605** (F1 ódio 0,25 → 0,30 → 0,44).

`scripts/avalia_limpo.py` agora mostra também `macroF1_tweets` (só o teste) e `macroF1_55chan` (posts longos fora do treino).

### 12.2 Professor BERTimbau + destilação

O BERTimbau (`neuralmind/bert-base-portuguese-cased`, licença **MIT**, gratuito) é usado só no treino:

1. `professor:configs\v5\professor.yaml` — ajuste fino do BERTimbau nos dados v5 (melhor época pela validação limpa),
   mede na régua limpa (`reports/professor_bertimbau_v5.json`) e gera:
   - `data/destilacao/professor_v5.parquet`: probabilidade de cada classe para cada texto do treino;
   - `data/destilacao/tweets_professor_v5.parquet`: 150 mil tweets sem rótulo, rotulados pelo professor.
2. `configs\v5\neural_destilado.yaml` / `transformer_destilado.yaml` — o **nosso** modelo aprende
   50% com o rótulo humano e 50% imitando o professor (temperatura 2), mais 60 mil tweets onde só o professor ensina.

O modelo que vai para produção continua sendo o nosso (pequeno e rápido). Antes de rodar: `pip install transformers`.

### 12.3 Dataset v6: regras novas (23/out, 15h)

Testes manuais do Pedro viraram regra:
- **genitália / ato sexual citado = SENSIVEL**, mesmo em piada ou pergunta ("eu amo xota", "em chuva de piroca...",
  "se eu mandar foto da rola aqui no grupo"). Palavrão de xingamento ("vai tomar no cu", "pau no cu") continua como antes.
  Lista de termos em `scripts/regra_sensivel.py`; aplicada no treino e na validação (`--regra-sensivel`) e na régua limpa.
- **xenofobia indireta = OFENSIVO** ("eu fico triste que o nordestino está feliz"): 240 frases em
  `data/extra/sintetico_regras_v6.csv` (indiretas = OFENSIVO, com contraexemplos neutros sobre os mesmos grupos).

Baseline na régua limpa (já com a regra nova): v5 0,604 → **v6 0,642** (F1 sensível 0,54 → 0,66).

## 13. Experimentos de 25/out/2026 (neural destilado v6)

Feitos pelo Claude do terminal; régua limpa medida depois pelo Claude do chat (1.753 textos).

| experimento | o que muda | régua limpa | ódio | sensível |
|---|---|---:|---:|---:|
| referência (23/out) | neural destilado v6 | 0,629 | 0,43 | 0,64 |
| seed7 / seed123 | só a semente | 0,607 / 0,626 | 0,40 / 0,44 | 0,61 / 0,63 |
| valreal | validação sem ToxSyn (`val_ignorar_fontes: [toxsyn]`) | 0,631 | 0,44 | 0,64 |
| w2v | embeddings word2vec treinados nos tweets (`scripts/treina_embeddings.py`) | 0,641 | 0,45 | 0,68 |
| w2v_reg | w2v + mais regularização | 0,638 | 0,46 | 0,66 |
| w2v_seed7 / w2v_seed123 | w2v, outras sementes | 0,645 / 0,637 | 0,48 / 0,48 | 0,66 / 0,64 |
| ensemble 4 w2v | média das probabilidades | 0,649 | | |

- O word2vec é a única mudança que ajudou de forma consistente (~+0,02).
- Só trocar a semente muda até 0,02 → comparar sempre a média de 2–3 sementes.
- Juntar modelos dá +0,005–0,01. O gargalo segue sendo o DISCURSO_ODIO (F1 ~0,45).
- Em andamento: garimpo de 450 mil tweets pelo professor para achar ódio/sensível reais (dataset v6g).

### 13.1 Garimpo revisado (v6g) e professor fora-da-dobra (25/out, tarde)

**Garimpo.** O professor (BERTimbau v6) rotulou 450 mil tweets novos (`professor_bertimbau.py --garimpo 450000`, ~1h50 de GPU)
e, em paralelo, uma busca por termos de grupo (viado, sapatão, macaco, preto, nordestino, judeu, "mulher é"...) separou
3.194 tweets. Tudo que o professor marcou como ódio/sensível + a busca foi **relido à mão** (7.489 tweets) com as regras do
projeto. O professor acertava só **~8% do ódio e ~22% do sensível** que marcava (confunde tristeza com ideação suicida,
"gozar" de Portugal = zoar, palavrão intensificador, "cita grupo" com "ataca grupo"). Resultado em
`data/extra/tweets_garimpo_v6.csv`: 57 ódio, 924 sensível, 66 ofensivo, 6.442 NAO (contraexemplos). Os tweets que o
professor marcou e ninguém revisou (ex.: ~21 mil "ofensivos", 30% certos) **não entram**. Na build, a `--regra-sensivel`
não mexe nesses (`REVISADO_COM_REGRA`), para não desfazer "buceta de eleição" = intensificador = NAO.

**Professor fora-da-dobra** (`professor_bertimbau.py --config configs/v6/professor_oof.yaml --dobras 3`, ~1h45): o professor
normal concordava com 97,7% dos rótulos do próprio treino (decorou) — o rótulo suave era cópia do rótulo humano. Com 3 dobras,
cada texto é rotulado por um BERTimbau que não o viu: concordância 85,9%, certeza média 0,927.

Régua limpa **revisada** (13h40, 23 textos ajustados) — todos reavaliados nela:

| neural | sementes | média | ensemble 3 | ódio | sensível |
|---|---|---:|---:|---:|---:|
| destilado v6 original | 0,625 | 0,625 | – | 0,42 | 0,63 |
| + w2v | 0,641 / 0,639 / 0,632 | 0,637 | 0,644 | ~0,46 | ~0,65 |
| + garimpo (v6g) | 0,636 / 0,645 / 0,648 | 0,643 | **0,653** | ~0,45 | ~0,68 |
| + fora-da-dobra | 0,653 / 0,641 / 0,645 | **0,646** | 0,651 | ~0,44 | ~0,68 |
| ensemble dos 10 w2v | | | **0,657** | 0,46 | 0,69 |

- Garimpo: o sensível subiu de verdade; o ódio não (só 57 exemplos novos contra 6.442 contraexemplos).
- Fora-da-dobra: +0,003 na média (ruído). O professor passa a "ter dúvida", mas não ensina ódio melhor ao aluno.
- O DISCURSO_ODIO (~0,45) segue sendo o gargalo; o próximo passo é o v7 (usar o texto das fontes cruas rotulado pelo professor).

### 13.2 Plano v7 (25/out, 16h45)

Dataset v7 (revisados + NAO/SENSIVEL crus das fontes, OFENSIVO cru fora e rotulado pelo professor v7), word2vec v7 e
professor v7 (BERTimbau, **0,722** na régua nova). Alunos `configs/v7/neural_w2v_dest*.yaml`:

| aluno v7 | régua | ódio | sensível | escapou | limpo marcado |
|---|---:|---:|---:|---:|---:|
| semente 42 / 7 / 123 | 0,639 / 0,630 / 0,654 | 0,44 / 0,46 / 0,51 | 0,66 / 0,64 / 0,67 | 0,26–0,32 | 0,17–0,21 |
| ensemble 3 v7 | 0,648 | 0,48 | 0,66 | 0,28 | 0,19 |
| **ensemble 13 (10 w2v + 3 v7)** | **0,664** | 0,48 | 0,69 | 0,24 | 0,23 |

- O v7 sozinho empata (média 0,641), mas erra diferente (mais permissivo), e por isso soma no ensemble.
- Histórico na mesma régua: 1ª versão neural (22/out) 0,358 → v2 0,456 → v4 0,532 → v5 0,588 → v6 destilado 0,625 → **0,664**.

### 13.3 Rede universitária: v8 e v8x (25/out, 19h20–20h10)

Retreino dos 3 neurais do ensemble com `data/extra/campus_regras_v8.csv` (735 frases: assédio, ameaça, trote, cota/bolsa, apologia,
incentivo à autodestruição + contraexemplos). Teste separado `data/avaliacao/campus_teste.csv` (172 frases nunca treinadas).
Régua medida com texto normalizado (igual à API).

| ensemble | régua | campus bloqueado (modelo / com regras) | legítimo bloqueado |
|---|---:|---:|---:|
| v7 (produção) | 0,684 | 6% / 16% | 0% |
| v8 | 0,674 | 29% / 36% | 7% |
| v8x (campus 5x) | 0,659 | 34% / 39% | 9% |

O modelo aprende parte (rótulo certo nos positivos 7% → 44% no v8), mas com probabilidade baixa e à custa da régua e de falso positivo
em frases legítimas sobre cotas/nazismo. Não promovido. Próximo passo: ampliar as regras de texto e/ou coletar exemplos reais.

### 13.4 Regras por conceito (25/out, 20h40–21h05)

Em vez de mais treino: `src/detect_ofense/inference/regras_extra.py`, padrões escritos pela IDEIA (alvo + verbo, troca de favor por
sexo, grupo + generalização), rodando no texto sem acento, por cima do modelo. Conferência de falso positivo em 4 lugares:
contraexemplos do campus (0%), texto limpo da régua+validação (~0,4% acionam regra nova), 100 mil tweets comuns (0,06%, quase
tudo insulto real) e um holdout novo (`data/avaliacao/campus_holdout_regras.csv`). Uma lista de termos soltos ("fufas", "boiola")
foi testada e retirada: são muito usados de forma afetiva. Resultado: campus 16% → 100% bloqueado, 0% de legítimo bloqueado;
na régua o ódio bloqueado sobe de 47% para 54% e o limpo bloqueado vai de 8,3% para 8,9%.

