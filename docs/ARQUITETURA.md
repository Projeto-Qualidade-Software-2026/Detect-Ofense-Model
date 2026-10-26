# Arquitetura

## Visão geral

```
                 ┌────────────── TREINO (offline, no seu PC) ──────────────┐
 HateBR (7k)  ─┐ │                                                          │
               ├─▶ data/build.py ─▶ train/val/test ─▶ models/* ─▶ artifacts/<modelo>/<versão>
 ToLD-Br (21k)─┘ │  normaliza, une,                      │                  │
                 │  deduplica, separa       training/evaluate.py ─▶ reports/│
                 └──────────────────────────────────────────────────────────┘

                 ┌────────────── PRODUÇÃO (servidor, CPU basta) ───────────┐
 PHP ─HTTP─▶ api/app.py ─▶ inference/predictor.py ─▶ modelo ─▶ inference/policy.py ─▶ resposta
             (auth, limites)   (normaliza igual ao treino)       (approved/review/blocked)
                 └──────────────────────────────────────────────────────────┘
```

Três decisões guiam o projeto:

1. **Modelo e regra de negócio separados.** O modelo só devolve probabilidades. Quem decide
   `approved / review / blocked` é a política (`configs/policy.yaml`). Ficar mais rígido ou mais
   tolerante não exige retreino.
2. **Uma interface para todos os modelos** (`models/base.py`). Treino, avaliação e API não sabem
   qual modelo está por trás, então dá para comparar e trocar com uma variável de ambiente.
3. **Mesma normalização no treino e na API** (`text.py`). É a causa mais comum de modelo que vai
   bem no teste e mal em produção.

## Dados

Padrão: **dataset de moderação, 4 rótulos** (`scripts/build_moderacao.py`, `configs/data_moderacao.yaml`).

| rótulo | o que é | exemplos |
|---|---|---:|
| `NAO_OFENSIVO` | limpo | 54.431 |
| `OFENSIVO` | insulto, palavrão, agressão sem alvo em grupo protegido | 11.909 |
| `DISCURSO_ODIO` | ataque a grupo (raça, LGBT, mulheres, religião, origem...) | 23.129 |
| `SENSIVEL` | morte, sangue, violência, sexual, autolesão — não é ataque | 24 (!) |

- Fontes: OLID-BR, TuPyE (que já contém HateBR e ToLD-Br relabelados), Fortuna 2019, OffComBR-3,
  ToxSyn-PT (sintético, teto de 40%) e frases manuais. Detalhes em `data/moderacao/RELATORIO.md`.
- **Categorias** (multi-rótulo, auxiliares): conhecidas quando o texto é limpo (todas 0) ou quando a
  fonte anotou alguma; ofensivo/ódio sem categoria (Fortuna, OffComBR) fica NaN e a perda de
  categorias ignora essas linhas (*masked loss*). Aproximação: um texto com só "racismo" anotado
  conta como "insulto = 0", mesmo que a fonte não tenha olhado insulto.
- Split 80/10/10 estratificado por rótulo + fonte; frases manuais 3x só no treino.
- **Limiares são escolhidos na validação, nunca no teste.**

Legado: `configs/data.yaml` (`format: binario`) = HateBR + ToLD-Br, 2 rótulos. O código é o mesmo —
binário é só o caso C = 2. Para usar, ponha `data: configs/data.yaml` no config do modelo.
**Não misture** os dois: o TuPyE contém os textos do HateBR/ToLD-Br (vazamento entre treino e teste).

## Modelos

### Nível 1 — baseline
TF-IDF de palavras (1–2 gramas) + caracteres (2–5 gramas) → Regressão Logística.
Os n-gramas de caracteres pegam variações como "p0rra" e "vtnc". Uma regressão para o rótulo
ofensivo e uma por categoria.

### Nível 2 — neural
```
palavras ─▶ Embedding(200) ─▶ BiGRU(192) ─▶ [média ‖ máximo] ─▶ ofensivo (1) + categorias (6)
```
Vocabulário e embeddings aprendidos só com os dados de treino.

### Nível 3 — transformer
```
subpalavras BPE ─▶ Embedding + posição ─▶ 4 × [Atenção multi-cabeça → Feed-forward] ─▶ [CLS ‖ média] ─▶ cabeças
```
- Atenção implementada à mão (`MultiHeadSelfAttention`), pre-LayerNorm, ~7M parâmetros no config padrão.
- **Pré-treino MLM** (`scripts/pretrain.py`): esconde 15% dos tokens e o modelo aprende a adivinhar.
  Isso ensina português sem precisar de rótulo. Depois o treino de classificação parte desses pesos.
- O ganho do transformer depende de **muito texto no pré-treino** (`data/corpus/`). Com só 22 mil
  frases ele tende a empatar com o nível 2; com centenas de milhares/milhões de frases, passa à frente.

### Treino (níveis 2 e 3)
- Perda = BCE(ofensivo) + 0,5 × BCE mascarada(categorias), com peso para classes raras.
- AdamW, warmup + cosseno, *gradient clipping*, early stopping pelo F1 de validação.
- `amp: false` por padrão: a GTX 1660 não tem tensor cores e fp16 nela pode gerar NaN.

## Avaliação

Cada treino gera `reports/<modelo>_<versão>.json` com:
- **rótulo (4 classes)**: macro-F1, precisão/recall/F1 por rótulo e matriz de confusão
- **macro-F1 só em dados reais** (sem ToxSyn): o sintético é fácil (~0,97) e infla a média — este é
  o número honesto para o mundo real
- visão **"tem problema?" sim/não** (AUC, F1): comparável com os modelos binários antigos
- métricas por fonte e por categoria
- **simulação da política no teste**: % de problemático que escaparia como `approved`, % de limpo
  bloqueado e o que acontece com cada rótulo verdadeiro. São esses números que importam para moderação.

macro-F1 = média do F1 dos rótulos, ignorando rótulos com < 20 exemplos no conjunto (o SENSIVEL tem
~3 na validação: incluí-lo faria o early stopping escolher a época por sorte). O relatório também traz
`macro_f1_todos_rotulos`, com ele incluso.

## API

| Endpoint | Uso |
|---|---|
| `POST /v1/analyze` | 1 texto |
| `POST /v1/analyze/batch` | até 100 textos |
| `GET /health` | status + modelo carregado |
| `POST /v1/admin/reload-policy` | relê a política sem reiniciar |

- Autenticação por `X-API-Key` (comparação em tempo constante).
- Limite de tamanho do texto (`DETECT_MAX_CHARS`) → HTTP 413.
- Logs sem o conteúdo do texto.
- O cliente PHP tem *fallback*: se a API cair, devolve `review` e o PHP segue funcionando.

## Próximos passos

1. Treinar os três níveis completos no seu PC e comparar.
2. Montar um corpus PT-BR para o pré-treino e medir o ganho do transformer.
3. Calibrar `policy.yaml` com o relatório.
4. **Loop de aprendizado:** gravar no PHP as decisões dos moderadores (`review` → aprovado/bloqueado)
   e usar como novos exemplos rotulados. É assim que o modelo melhora com o uso real.
5. Avaliar com dados do domínio real (ex.: comentários do TPost), já que as fontes são Twitter,
   Instagram político e texto sintético.
6. **Ampliar o SENSIVEL** (meta 1.000–2.000 exemplos): sugestões em `data/moderacao/RELATORIO.md`.
