# MiniGPT de Poesias e Hinos Cristãos (Do Zero em PyTorch)

Projeto Integrador de Redes Neurais, Deep Learning, Big Data/Engenharia de Dados e MLOps (PIT), implementando um modelo de linguagem generativo baseado na arquitetura **Transformer (Decoder-only)** em nível de **palavras**, totalmente do zero em PyTorch (`3.158.208` parâmetros), sem modelos pré-treinados.

## Estrutura do Projeto

- `baixar_dados.py` — Extrai, higieniza e combina 4.341 obras cristãs (Harpa Cristã, Cantor Cristão, Salmos e Gospel contemporâneo) em `dados/acervo_cristao_completo.txt` (114.485 versos, 851.483 tokens) com embaralhamento determinístico (`seed=42`).
- `tokenizador.py` — Tokenizador léxico próprio em Python puro (`regex`) separando palavras, pontuações e quebras de linha.
- `baseline.py` — Modelo Baseline de Bigrama por palavras (`nn.Embedding(7143, 7143)`, sem atenção) no mesmo split 90/10 (`val_loss = 5.1823`, `PPL = 178.08`).
- `modelo.py` — Implementação do zero do MiniGPT (`Head`, `MultiHeadAttention`, `FeedForward`, `TransformerBlock`, `MiniGPT` e `generate` com Top-P, controle métrico e bônus de rimas).
- `treinar.py` — Loop de treinamento (`Forward` -> `CrossEntropyLoss` -> `Backward` -> `AdamW` + `CosineAnnealingLR`), salva o melhor checkpoint (`models/minigpt_biblico.pt` no passo 10.640: `val_loss = 3.8221`, `PPL = 45.70`), gera `graficos/curva_loss.png` e registra no MLflow.
- `registrar_mlflow.py` — Registra e consolida as runs comparáveis (Baseline e versões do MiniGPT) no experimento `MiniGPT-Poesias-Biblicas` do MLflow.
- `gerar.py` — Teste rápido direto no terminal.
- `app.py` — API REST FastAPI (`/`, `/gerar`, `/health`, `/metricas`, `/grafico-loss`, `/docs`) + interface web simples.
- `Dockerfile` / `docker-compose.yml` — Empacotamento leve em CPU para servir a inferência em produção.

## Como Executar Localmente

```powershell
.\.venv\Scripts\Activate.ps1
python baixar_dados.py
python baseline.py
python treinar.py
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Acesse: `http://127.0.0.1:8000` (interface) ou `http://127.0.0.1:8000/docs` (Swagger API).

## MLOps — DVC (Versionamento de Dados e Pipeline)

```powershell
.\.venv\Scripts\dvc.exe status
.\.venv\Scripts\dvc.exe dag
.\.venv\Scripts\dvc.exe metrics show
```
Para reproduzir todo o pipeline (`preparar` $\to$ `baseline` $\to$ `treinar`):
```powershell
.\.venv\Scripts\dvc.exe repro
```

## MLOps — MLflow (Rastreamento de Experimentos)

```powershell
.\.venv\Scripts\python.exe registrar_mlflow.py
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```
Acesse o painel do MLflow em: `http://127.0.0.1:5000`

## MLOps — Docker (Container de Inferência)

```powershell
docker build -t ia-biblica:1.0 .
docker run --rm -p 8000:8000 ia-biblica:1.0
```
Ou via Docker Compose:
```powershell
docker compose up --build
```
Teste o healthcheck após subir o container: `http://127.0.0.1:8000/health`

## Riscos e limitações

- **Domínio restrito (Trilha E):** A rede possui `3.158.208` parâmetros e janela causal de `T = 48` tokens, projetada apenas para composição poética sacra em português; não possui conhecimento geral nem deve ser usada como chatbot aberto.
- **Viés do acervo:** O corpus combina `3.000` letras gospel contemporâneas com `638` hinos da Harpa Cristã, `553` do Cantor Cristão e `150` Salmos, tendendo ao vocabulário evangélico brasileiro moderno quando o prompt é curto.
- **Uso inadequado:** Não deve ser utilizada como fonte teológica oficial, referência doutrinária ou citação bíblica literal.
- **Limitações técnicas:** Palavras fora do vocabulário de `7.143` tokens (`freq_min = 5`) são mapeadas para `<unk>` e bloqueadas na geração; textos muito longos (>100 tokens) podem perder coerência com o verso inicial devido ao deslizamento da janela `T = 48`.
