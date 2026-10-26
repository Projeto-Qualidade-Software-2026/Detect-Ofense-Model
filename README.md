# detect-ofense-model

Detector de conteúdo **ofensivo e sensível em português**, com modelos **treinados do zero**
(nenhum peso pré-treinado de terceiros) e uma **API HTTP** para o seu projeto PHP consumir.

```
PHP  ──POST /v1/analyze──▶  API FastAPI  ──▶  modelo próprio  ──▶  política de decisão
     ◀── status: approved | review | blocked + rótulo + scores + categorias + motivos ──┘
```

Os detalhes de cada camada estão em [`docs/ARQUITETURA.md`](docs/ARQUITETURA.md).
**Como treinar, o que são os pesos e como evitar under/overfitting:** [`docs/GUIA_TREINO.md`](docs/GUIA_TREINO.md).

## Os 3 níveis de modelo

| Nível | Modelo | O que é | Onde treina |
|---|---|---|---|
| 1 | `baseline` | TF-IDF (palavras + caracteres) + Regressão Logística | CPU, segundos |
| 2 | `neural` | Embedding + BiGRU em PyTorch, vocabulário próprio | CPU ou GPU, minutos |
| 3 | `transformer` | Mini-transformer escrito à mão, tokenizer BPE próprio, pré-treino MLM opcional | GPU recomendada |

Todos seguem a mesma interface, então a API troca de modelo só mudando `DETECT_MODEL` no `.env`.
O baseline é a régua: os níveis 2 e 3 só valem a pena se baterem ele no `scripts/compare.py`.

Cada modelo prevê duas coisas ao mesmo tempo:
- **rótulo** (um entre 4, probabilidades somam 1): `NAO_OFENSIVO`, `OFENSIVO`, `DISCURSO_ODIO`, `SENSIVEL`
- **categorias** (0–1 cada, multi-rótulo): `insulto`, `obsceno`, `racismo`, `lgbtfobia`, `misoginia`,
  `xenofobia`, `intolerancia_religiosa`, `capacitismo`, `etarismo`, `gordofobia`, `aparencia`, `politico`, `ideologia`

Dados: ~89 mil textos de 6 fontes (OLID-BR, TuPyE, Fortuna 2019, OffComBR-3, ToxSyn-PT e frases
manuais), montados por `scripts/build_moderacao.py`. Fontes, licenças e decisões em
[`data/moderacao/RELATORIO.md`](data/moderacao/RELATORIO.md).

## Setup (Windows, PowerShell)

Requer Python 3.11 ou 3.12.

```powershell
cd C:\Github\detect-ofense-model
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# PyTorch com CUDA para a GTX 1660 (se der erro, use a linha de CPU)
pip install torch --index-url https://download.pytorch.org/whl/cu126
# pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
python -c "import torch; print('GPU:', torch.cuda.is_available())"

copy .env.example .env    # depois edite a DETECT_API_KEY
```

## Jeito rápido (Windows): scripts prontos

```powershell
# treina um modelo (na 1ª vez cria o .venv e instala tudo, inclusive PyTorch com CUDA)
powershell -ExecutionPolicy Bypass -File .\treinar.ps1 -Config configs\neural.yaml

# roda a fila de experimentos de configs\fila.txt (para deixar rodando à noite; o PC não dorme)
powershell -ExecutionPolicy Bypass -File .\fila_noite.ps1
```

Logs ficam em `logs\`, relatórios e gráficos em `reports\`.

## Fluxo de uso (passo a passo)

```powershell
# 1. Baixa as fontes e monta data/moderacao/{train,val,test}.csv (4 rótulos)
python scripts/build_moderacao.py
#    (legado: python scripts/prepare_data.py monta o binário HateBR + ToLD-Br em data/processed/)

# 2. Treina os níveis (cada um gera artifacts/<modelo>/<versão>/ e reports/<modelo>_<versão>.json)
python scripts/train.py --config configs/baseline.yaml
python scripts/train.py --config configs/neural.yaml --device cuda

# 2b. Nível 3: pré-treino (aprende português) e depois classificação
python scripts/pretrain.py --device cuda
python scripts/train.py --config configs/transformer.yaml --device cuda

# 3. Compara tudo e investiga
python scripts/compare.py
python scripts/error_analysis.py --model neural     # onde erra + fila para rotular
python scripts/inspect_weights.py --words-only      # pesos aprendidos pelo baseline
python scripts/sweep_baseline.py                    # regularização x under/overfitting

# 4. Testa no terminal
python scripts/predict.py --model neural "cala a boca, seu lixo"

# 5. Sobe a API (docs interativas em http://localhost:8000/docs)
python scripts/serve.py --model baseline
```

Tempo estimado no seu PC (Ryzen 7 5700X + GTX 1660): baseline ~20s; neural ~1 min/época na CPU e
bem menos na GPU; transformer: pré-treino de 10 épocas em dezenas de minutos na GPU.

> **Corpus para o pré-treino:** coloque arquivos `.txt` em português (uma frase por linha) em
> `data/corpus/`. Sem eles o pré-treino usa só os ~72 mil textos de treino.
> Quanto mais texto (comentários, notícias, Wikipédia PT), melhor o transformer entende a língua.

## Contrato da API

`POST /v1/analyze` — header `X-API-Key: <DETECT_API_KEY>`

```json
{ "text": "texto do usuário", "id": "comentario-123", "metadata": {"user_id": 7} }
```

Resposta:

```json
{
  "request_id": "a6ebc0ca…",
  "id": "comentario-123",
  "status": "blocked",
  "label": "DISCURSO_ODIO",
  "label_scores": { "NAO_OFENSIVO": 0.06, "OFENSIVO": 0.12, "DISCURSO_ODIO": 0.81, "SENSIVEL": 0.01 },
  "offensive_score": 0.94,
  "categories": { "racismo": 0.88, "insulto": 0.41, "…": 0.0 },
  "reasons": [
    { "rule": "label:DISCURSO_ODIO", "score": 0.81, "threshold": 0.7, "action": "blocked" },
    { "rule": "category:racismo", "score": 0.88, "threshold": 0.6, "action": "review" },
    { "rule": "offensive", "score": 0.94, "threshold": 0.5, "action": "review" }
  ],
  "model": { "name": "neural", "version": "20261022-202426" },
  "latency_ms": 12.8,
  "metadata": { "user_id": 7 }
}
```

| status | significado sugerido no PHP |
|---|---|
| `approved` | publica |
| `review` | segura e manda para moderação humana |
| `blocked` | não publica |

- `label` = rótulo mais provável; `label_scores` = probabilidade de cada um (somam 1).
- `offensive_score` = 1 − P(NAO_OFENSIVO) = "chance de ter algum problema" (mantido por compatibilidade).
- `SENSIVEL` (morte, sangue, violência, sexual, autolesão) por padrão só vai para `review`, nunca `blocked`.

Outros endpoints: `POST /v1/analyze/batch` (até 100 textos), `GET /health`,
`POST /v1/admin/reload-policy` (relê a política sem reiniciar).

A API **não loga o texto** dos usuários, só id, status, score e latência.

## Integração PHP

[`integration/php/OffenseDetectorClient.php`](integration/php/OffenseDetectorClient.php) não tem dependências
(só `ext-curl`). Se a API cair, ele devolve `review` por padrão (configurável) em vez de quebrar o PHP.

```php
$client = new OffenseDetectorClient('http://127.0.0.1:8000', getenv('DETECT_API_KEY'));
$r = $client->analyze($texto, (string) $comentario->id);
```

Veja `integration/php/exemplo.php` e `integration/php/LaravelExemplo.php`.

## Ajustando a decisão sem retreinar

`configs/policy.yaml` define os limiares de `review` e `blocked` por rótulo (mais rígidos para
`DISCURSO_ODIO`) e por categoria (racismo, lgbtfobia etc. mandam para revisão). Use o relatório em `reports/` para calibrar: ele mostra,
no conjunto de teste, quanto conteúdo ofensivo escaparia como `approved` e quanto conteúdo limpo seria
bloqueado injustamente.

## Testes

```powershell
pytest
```

## Estrutura

```
configs/            data.yaml, baseline.yaml, neural.yaml, transformer.yaml, policy.yaml
data/raw/           datasets originais (baixados, fora do git)
data/processed/     train/val/test.csv unificados
data/corpus/        .txt extras para o pré-treino do transformer
src/detect_ofense/
  text.py           normalização (igual no treino e na API)
  tokenization.py   vocabulário por palavra e BPE, treinados do zero
  data/             download, unificação dos datasets, leitura dos splits
  models/           baseline, neural (BiGRU), transformer (atenção à mão), base comum
  training/         treino, pré-treino MLM, métricas
  inference/        predictor + política de decisão
  api/              FastAPI (contrato e endpoints)
configs/experiments/ configs didáticos de underfitting e overfitting
scripts/            CLIs: prepare_data, train, pretrain, compare, predict, serve,
                    error_analysis, inspect_weights, sweep_baseline
integration/php/    cliente PHP + exemplos
tests/
artifacts/          modelos treinados (fora do git)
reports/            métricas de cada treino (fora do git)
```

## Licença dos dados

HateBR e ToLD-Br têm licenças próprias e são para pesquisa. Cite os autores em trabalhos acadêmicos
(Vargas et al., 2022 — HateBR; Leite et al., 2020 — ToLD-Br) e confira as licenças antes de uso comercial.

## Produção (Docker + deploy)

Em produção a IA roda como container na VM do TPost, só na rede interna do Docker (o Laravel chama `http://detect:8000`).

```bash
docker build -t detect-ofense-model .
docker run --rm -p 8000:8000 -e DETECT_API_KEY=segredo detect-ofense-model
curl -X POST localhost:8000/v1/analyze -H "X-API-Key: segredo" -H "Content-Type: application/json" -d '{"text":"vou te matar"}'
```

- A imagem usa `DETECT_MODEL=ensemble` (CPU) e leva os 3 modelos de `configs/ensemble_producao.yaml`, versionados em `artifacts/neural/`.
  Para trocar o modelo de produção: treine, copie a pasta nova para `artifacts/neural/`, ajuste `configs/ensemble_producao.yaml` e o `.gitignore`.
- `.github/workflows/ci.yml`: build da imagem (instala o `requirements.txt`) + teste de fumaça; em `develop` faz deploy em **homolog** e em `main`
  em **production** (com aprovação), pelo mesmo caminho do Backend (ghcr.io → SSH → `docker compose pull/up detect`).
- O serviço `detect` é declarado no `docker-compose.yml` do repositório Backend (`infra/app`). A chave `DETECT_API_KEY` fica no `.env` de cada ambiente na VM.
- O repositório precisa dos mesmos secrets/variables do Backend em cada environment: `SSH_KEY`, `SSH_KNOWN_HOSTS` (secrets) e `SSH_HOST`, `DEPLOY_PATH` (variables).
