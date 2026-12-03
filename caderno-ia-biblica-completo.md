# Caderno do Projeto — IA de Nicho do Zero (Nova IA: Poesias e Hinos Bíblicos)

**Aluno:** Ismael  
**Turma:** Projeto Integrador — PIT  
**Grupo/projeto:** IA Bíblica — MiniGPT  
**Integrantes:** Ismael  
**Checkpoints concluídos:** 52/65

## O projeto: construir uma IA de nicho do zero

**Pergunta:** Qual problema real o grupo pretende resolver, para quem, e por que uma IA é adequada para esse problema?

**Resposta (Nova IA — MiniGPT Bíblico):**
O grupo desenvolveu o Compositor de Poesias e Hinos Bíblicos (MiniGPT), uma IA generativa de nicho voltada para estudantes, músicos e pesquisadores de literatura sacra que precisam compor ou gerar rascunhos de versos e estrofes cristãs em português a partir de um início de frase ou tema bíblico. Uma IA generativa Transformer é adequada porque a poesia sacra possui forte paralelismo sintático, métrica regular e dependências contextuais de médio alcance (rimas e estrofes de 4 versos) que modelos estatísticos simples não capturam.

## Cronograma de 5 semanas e entregas intermediárias

**Pergunta:** Como o grupo distribuiu responsabilidades e quais evidências pretende entregar em cada semana?

**Resposta (Nova IA — MiniGPT Bíblico):**
Dividimos o ciclo do projeto em entregas incrementais: (1) Engenharia de Dados: extração, limpeza e consolidação de 4 acervos públicos em dados/acervo_cristao_completo.txt (baixar_dados.py e tokenizador.py); (2) Baseline: implementação e avaliação do ModeloBigrama no mesmo split 90/10 (baseline.py); (3) Modelagem Deep Learning: construção do Transformer causal do zero em PyTorch (modelo.py) e treino completo de 14.000 passos na CPU (treinar.py); (4) MLOps e Produto: registro de 4 runs comparáveis no MLflow (sqlite:///mlflow.db), versionamento de dados e pipeline com DVC (dvc.yaml e dvc.lock), empacotamento Docker (Dockerfile) e API FastAPI com interface web (app.py).

## Ambiente, Git e estrutura do repositório

**Pergunta:** Como o ambiente foi preparado para ser reproduzível? Registre Python, PyTorch, Git, ambiente virtual e estrutura do repositório.

**Resposta (Nova IA — MiniGPT Bíblico):**
O ambiente é isolado e reproduzível usando Python 3.13.15 e ambiente virtual .venv na raiz do projeto. As dependências estão listadas em requirements.txt (torch, matplotlib, fastapi, uvicorn, pydantic, mlflow, dvc). O repositório utiliza Git (.git e .gitignore), DVC (.dvc/, dvc.yaml, dvc.lock, dados/letras-txt.zip.dvc) e MLflow (sqlite:///mlflow.db). Estrutura modular: baixar_dados.py (ETL), tokenizador.py (léxico e estrofes), baseline.py (linha de base), modelo.py (arquitetura Transformer), treinar.py (treino e validação), registrar_mlflow.py (MLOps), gerar.py (CLI), app.py (API/UI), dados/, models/ e graficos/.

## Transformar um problema real em tarefa de aprendizado

**Pergunta:** Qual é a entrada, a saída esperada, a unidade de predição e a métrica de sucesso da IA?

**Resposta (Nova IA — MiniGPT Bíblico):**
Entrada: string de texto inicial (prompt), modo ('frase' ou 'tema'), tamanho de geração (15 a 120 tokens), temperatura (0.3 a 1.4) e opção de rima. Unidade de predição: o próximo token (palavra, sinal de pontuação ou quebra de linha '\n') em uma janela causal de T = 48 tokens. Saída: texto poético estruturado em estrofes de 4 versos acompanhado de métricas JSON (tempo_ms, tokens_gerados, caracteres, perplexidade, val_loss). Métricas de sucesso: Cross-Entropy Loss de validação e Perplexidade (exp(loss)), superando o Baseline Bigrama (val_loss = 5.1823 | PPL = 178.08).

## Dados: origem, qualidade, volume, velocidade e valor

**Pergunta:** De onde vêm os dados, quais problemas de qualidade foram encontrados e como o grupo evitou vazamento entre treino, validação e teste?

**Resposta (Nova IA — MiniGPT Bíblico):**
Os dados vêm de 4 repositórios públicos no GitHub: Harpa Cristã (638 hinos), Cantor Cristão (553 hinos), Salmos Bíblicos ACF (150 capítulos) e damarals/letras (arquivo bruto letras-txt.zip de 88,25 MB, do qual filtramos 3.000 letras gospel entre 35 e 350 palavras). O corpus curado (dados/acervo_cristao_completo.txt, 3,48 MB) soma 4.341 obras, 114.485 versos, 3.422.297 caracteres e 851.483 tokens. Problemas tratados em baixar_dados.py: remoção de cifras ([Coro], [2x], (Refrão)), vocalizações ('oh oh', 'lalala'), duplicatas consecutivas e normalização de contrações. Prevenção de leakage: embaralhamento determinístico por obra inteira (random.Random(42).shuffle) e split 90% treino (766.334 tokens) / 10% validação (85.149 tokens), mantendo val_data isolado da atualização de pesos. Limitação documentada: o vocabulário (freq_min=5, |V|=7.143) foi montado antes do corte 90/10 e não há terceiro split de teste em disco (avaliação final feita em prompts inéditos).

## Baseline e regressão linear: a ponte para redes neurais

**Pergunta:** Qual baseline foi construído e qual resultado ele obteve? Por que ele é uma referência justa para comparar a rede neural?

**Resposta (Nova IA — MiniGPT Bíblico):**
Construímos o ModeloBigrama em baseline.py: uma tabela nn.Embedding(7143, 7143) que prevê o próximo token olhando apenas 1 token anterior (contexto T=1), sem autoatenção e sem camadas ocultas, treinado por 800 passos com AdamW (lr=2e-2) e CrossEntropyLoss sobre o mesmo corpus e split 90/10. Resultado: val_loss = 5.1823 e Perplexidade = 178.08 (texto desconexo). Ele é uma referência justa porque isola o ganho real da arquitetura Transformer com janela T=48 e atenção multi-cabeça.

## Do neurônio à rede: forward, ativação e backpropagation

**Pergunta:** Descreva a rede construída pelo grupo: camadas, ativações, parâmetros e o caminho forward → loss → backward → atualização dos pesos.

**Resposta (Nova IA — MiniGPT Bíblico):**
MiniGPT (Transformer Decoder-Only em modelo.py) construído 100% do zero em PyTorch com 3.158.208 parâmetros inicializados com Normal(0, 0.02): token_embedding (7143 x 192) + position_embedding (48 x 192) -> 4 blocos TransformerBlock (L=4) com Pre-LayerNorm, MultiHeadAttention (h=6 cabeças, head_dim=32, máscara causal triangular inferior torch.tril e divisão por sqrt(32)), conexão residual, FeedForward MLP (192 -> 768 -> 192 com ativação GELU e dropout=0.18) -> ln_final -> lm_head (192 -> 7143) com weight tying junto ao token_embedding. Caminho de treino (treinar.py): Forward produz logits (B, T, 7143) -> CrossEntropyLoss -> loss.backward() (Regra da Cadeia) -> clip_grad_norm_(1.0) -> AdamW.step().

## Dataset, DataLoader, batch, epoch e reprodutibilidade

**Pergunta:** Como Dataset, DataLoader, batch, epoch, shuffle e seed foram configurados? O que isso muda no treinamento?

**Resposta (Nova IA — MiniGPT Bíblico):**
Por se tratar de sequência contínua de linguagem (851.483 tokens), implementamos amostragem determinística em mini-lotes via get_batch(split) em treinar.py com seed fixa (torch.manual_seed(42)), T = 48 tokens e batch_size = 32 (1.536 previsões de próximo token por passo). O treino sorteia janelas aleatórias em train_data (766.334 tokens), enquanto a avaliação roda separadamente na função avaliar_loss() com model.eval() e @torch.no_grad() sobre 30 lotes de val_data (85.149 tokens), sem nunca atualizar os pesos.

## Trilhas técnicas: escolha o modelo pelo problema

**Pergunta:** Qual trilha de IA foi escolhida e por que essa arquitetura combina com o problema e os dados?

**Resposta (Nova IA — MiniGPT Bíblico):**
Escolhemos a Trilha E — Pequeno modelo de linguagem (Tokenizer próprio + Transformer causal), pois o problema exige geração sequencial de texto poético em domínio restrito e controlado, onde dependências de médio alcance (estrutura de versos, paralelismo bíblico e rimas entre linhas) são essenciais.

## Regressão neural para previsão numérica

**Pergunta:** Se o projeto é de regressão: quais features entram na rede, qual valor é previsto e quais métricas serão usadas?

**Resposta (Nova IA — MiniGPT Bíblico):**
Não se aplica a este projeto (seguimos a Trilha E — Modelo de Linguagem Causal).

## Classificação tabular ou de texto

**Pergunta:** Se o projeto é de classificação: quais classes existem, como está o balanceamento e como a saída da rede será interpretada?

**Resposta (Nova IA — MiniGPT Bíblico):**
Não se aplica a este projeto (seguimos a Trilha E — Modelo de Linguagem Causal).

## Visão computacional com CNN treinada do zero

**Pergunta:** Se o projeto usa imagens: como elas foram padronizadas, quais convoluções foram usadas e quais transformações são permitidas?

**Resposta (Nova IA — MiniGPT Bíblico):**
Não se aplica a este projeto (seguimos a Trilha E — Modelo de Linguagem Causal).

## Sistema de recomendação com embeddings próprios

**Pergunta:** Se o projeto é de recomendação: quais entidades recebem embeddings e como positivos/negativos são formados no treino?

**Resposta (Nova IA — MiniGPT Bíblico):**
Não se aplica a este projeto (seguimos a Trilha E — Modelo de Linguagem Causal).

## Pequeno modelo de linguagem: tokenizer + Transformer causal

**Pergunta:** Se o projeto usa linguagem: como o texto é tokenizado, qual contexto máximo foi escolhido e como o modelo gera ou classifica texto?

**Resposta (Nova IA — MiniGPT Bíblico):**
O texto é tokenizado em nível de palavras, pontuações e quebras de linha ('\n') via regex própria em tokenizador.py (PADRAO_TOKEN), com corte freq_min = 5 resultando em vocabulário |V| = 7.143 tokens (incluindo <unk>). O contexto máximo causal é T = 48 tokens (~260 caracteres, cerca de 3 a 4 versos). A geração ocorre de forma autorregressiva em generate() (modelo.py) usando temperatura (0.55), Top-K (6), Nucleus Sampling Top-P (0.85), bloqueio de trigrama repetido (ngram=3), penalidade de repetição (1.18), regra de métrica mínima (min_palavras_linha=4) e bônus fonético de rima (+2.5).

## Loss, sigmoid, softmax e cross-entropy

**Pergunta:** Qual função de perda foi escolhida e por que ela é coerente com a tarefa? Explique o que significa a loss diminuir.

**Resposta (Nova IA — MiniGPT Bíblico):**
Utilizamos CrossEntropyLoss (Entropia Cruzada Categórica) comparando os logits de dimensão 7.143 contra o índice real do próximo token. A camada de saída lm_head tem tamanho 7.143 porque equivale exatamente ao tamanho do vocabulário |V|, gerando uma pontuação para cada token possível antes da Softmax. Diminuir a loss significa reduzir a divergência entre a distribuição prevista e os versos reais (e reduz exponencialmente a Perplexidade = exp(loss)). Comparamos múltiplas taxas de aprendizado entre runs: 2e-2 no Baseline, 6e-4 -> 5e-5 no refinamento MiniGPT-3L (val_loss 4.1715) e 1e-3 -> 1e-4 com CosineAnnealingLR no MiniGPT-4L (val_loss 3.8221).

## Treinamento completo, checkpoints e early stopping

**Pergunta:** Quais hiperparâmetros foram usados no melhor treino e qual checkpoint foi selecionado? Registre sinais de overfitting ou underfitting.

**Resposta (Nova IA — MiniGPT Bíblico):**
Melhor treino (treinar.py): L=4, d=192, h=6, T=48, batch_size=32, dropout=0.18, AdamW (lr=1.0e-3 com CosineAnnealingLR até eta_min=1.0e-4, weight_decay=0.02), clip_grad_norm_(1.0), 14.000 passos em 10 threads CPU (7.656,2 s / ~2h07m). Checkpoint selecionado: passo 10.640 (models/minigpt_biblico.pt, 12,42 MB), onde val_loss atingiu o mínimo global de 3.8221 (PPL = 45.70, train_loss = 2.3602). Sinal de overfitting monitorado: entre os passos 10.640 e 14.000, train_loss continuou caindo até 2.2086 enquanto val_loss subiu para 3.9191; por isso o salvamento condicional preservou os pesos ótimos do passo 10.640.

## Métricas, matriz de confusão e análise de erros

**Pergunta:** Quais métricas foram usadas na validação e no teste reservado? Mostre pelo menos um erro real e explique o que ele revela.

**Resposta (Nova IA — MiniGPT Bíblico):**
Comparação direta na validação: Baseline Bigrama atingiu val_loss = 5.1823 (Perplexidade = 178.08) contra val_loss = 3.8221 (Perplexidade = 45.70) do MiniGPT — redução de 74,34% na perplexidade. Erros qualitativos analisados e mitigados: (1) palavra solta de 1 token isolada na 1ª linha ('sol\n...') -> mitigado com min_palavras_linha=4; (2) desconexão temática em prompts de 1 palavra -> mitigado com modo 'tema' (ABERTURAS_TEMATICAS); (3) loops repetitivos em gerações longas -> mitigado com bloqueio de trigrama (ngram=3) e penalidade 1.18; (4) pontuação no início de verso ou consecutiva ('..', ', pois') -> mascarada com -inf na decodificação; (5) palavras OOV (<unk>) bloqueadas na saída; (6) mistura entre vocabulário clássico da Harpa e gospel moderno.

## MLflow: rastrear experimentos em vez de confiar na memória

**Pergunta:** Quais experimentos foram registrados no MLflow e qual hipótese foi testada em cada mudança?

**Resposta (Nova IA — MiniGPT Bíblico):**
Configuramos o MLflow (3.18.0) com backend SQLite (sqlite:///mlflow.db) e experimento 'MiniGPT-Poesias-Biblicas', acessível em http://127.0.0.1:5000. Registramos 4 runs comparáveis reais: (1) 1-baseline-bigrama (PPL 178.08); (2) 2-minigpt-L3-refinamento-4500steps (PPL 64.81, 1.43M params); (3) 3-minigpt-L4-d192-h6-8000steps (PPL 72.08, 3.03M params); e (4) 4-minigpt-L4-d192-h6-14000steps-producao (melhor run, val_loss 3.8221, PPL 45.70, 3.15M params), com métricas por passo e artefatos anexados (curva_loss.png, metricas_treino.json e minigpt_biblico.pt).

## DVC: versionar dados e pipeline sem colocar datasets no Git

**Pergunta:** Quais arquivos/dados são versionados pelo DVC e como outra pessoa reproduz exatamente a versão usada no melhor modelo?

**Resposta (Nova IA — MiniGPT Bíblico):**
O DVC (3.67.1) está inicializado no repositório (.dvc/) e rastreia o arquivo bruto de 88,25 MB via dados/letras-txt.zip.dvc (MD5 7bb913b4bfeb114a5afba12744788788), mantendo-o fora do Git. O pipeline completo está definido em dvc.yaml e travado por hashes MD5 em dvc.lock com 3 estágios: preparar -> baseline e treinar (com metricas_baseline.json e metricas_treino.json registradas como métricas DVC e curva_loss.png / minigpt_biblico.pt como saídas). Comandos validados: dvc status ('Data and pipelines are up to date.'), dvc dag e dvc metrics show.

## Testes: validar pipeline, shapes e invariantes

**Pergunta:** Quais testes automatizados ou verificações foram criados para dados, shapes, treino e inferência?

**Resposta (Nova IA — MiniGPT Bíblico):**
Realizamos validações práticas por scripts e chamadas HTTP reais nos endpoints /health, /metricas e /gerar (testando prompts de frase como 'Grande é o Senhor' e temas como 'Sol', 'Cruz', 'Paz' e 'Noite'), além da validação da métrica mínima de verso e bloqueio de pontuação. Pendência mapeada no checklist: formalizar uma suíte automatizada pytest em pasta tests/ para checar shapes, passo de backward e contratos da API em CI.

## Inferência: transformar checkpoint em uma função previsível

**Pergunta:** Como o checkpoint vira uma função de inferência estável? Quais pré-processamentos precisam ser idênticos aos do treino?

**Resposta (Nova IA — MiniGPT Bíblico):**
Em app.py, a função carregar_tudo() carrega models/minigpt_biblico.pt uma única vez na inicialização do servidor, instancia MiniGPT(..., dropout=0.0), ativa model.eval() e reconstrói os exatos dicionários stoi/itos a partir do objeto 'vocab' salvo dentro do próprio checkpoint .pt. Durante a geração, generate() executa decorada com @torch.no_grad() e usa exatamente o mesmo tokenizador.py do treinamento.

## API com FastAPI e contrato de entrada

**Pergunta:** Qual contrato da API foi definido? Registre endpoint, entrada, saída e pelo menos um exemplo de chamada.

**Resposta (Nova IA — MiniGPT Bíblico):**
API implementada em FastAPI (app.py) com validação Pydantic (PedidoGeracao: prompt, tamanho [15..120], temperatura [0.3..1.4], rima, modo). Rotas: GET /health (status e metadados do checkpoint), POST /gerar (inferência retornando texto, palavras_desconhecidas e métricas de tempo/PPL), GET /metricas (Baseline vs MiniGPT), GET /grafico-loss (PNG) e documentação automática em /docs. Exemplo: POST http://127.0.0.1:8000/gerar com {"prompt": "Cruz", "modo": "tema", "tamanho": 50, "temperatura": 0.55}.

## Interface mínima para demonstrar o caso de uso

**Pergunta:** Como a interface demonstra o caso de uso real sem esconder as limitações do modelo?

**Resposta (Nova IA — MiniGPT Bíblico):**
A rota GET / serve uma interface web HTML simples, direta e sem excessos visuais, permitindo escolher o modo (Início de Verso vs Tema/Inspiração), ajustar tokens e temperatura, ativar harmonização de rimas, visualizar o tempo de inferência/perplexidade e consultar a tabela comparativa (Baseline vs MiniGPT) e a curva de loss.

## Docker: empacotar a inferência

**Pergunta:** Como o projeto foi empacotado no Docker e quais comandos reproduzem a execução em outra máquina?

**Resposta (Nova IA — MiniGPT Bíblico):**
O empacotamento para produção foi estruturado em Dockerfile, .dockerignore e docker-compose.yml usando python:3.13-slim com PyTorch CPU-only, FastAPI, Uvicorn e Pydantic, usuário não-root (appuser) e HEALTHCHECK apontando para http://localhost:8000/health. O .dockerignore exclui dados/ brutos, .venv/ e mlruns/ para manter a imagem enxuta. Comandos: 'docker build -t ia-biblica:1.0 .' e 'docker run --rm -p 8000:8000 ia-biblica:1.0' (aguardando apenas abrir o Docker Desktop na máquina para executar o build).

## Aurora BR: conectando todos os conceitos

**Pergunta:** Que conceito observado na Aurora ajudou o grupo a compreender ou justificar uma decisão do próprio projeto?

**Resposta (Nova IA — MiniGPT Bíblico):**
A análise do estudo de caso Aurora BR reforçou a importância de manter um domínio estrito (Trilha E) quando se treina um Transformer pequeno na CPU, evitando esperar conhecimento enciclopédico geral de uma rede de 3,15M parâmetros e priorizando qualidade da limpeza textual, tokenização consistente e baseline claro.

## Privacidade, viés, segurança e limites

**Pergunta:** Quais riscos de privacidade, viés, uso indevido ou erro existem no nicho escolhido e quais limites o grupo definiu?

**Resposta (Nova IA — MiniGPT Bíblico):**
Privacidade: 100% dos dados são obras públicas históricas (Harpa, Cantor, Salmos) e letras abertas (sem dados pessoais/PII). Viés: predominância do estilo evangélico brasileiro contemporâneo (3.000 obras vs 1.191 hinos clássicos e 150 Salmos). Limites de uso documentados na seção 'Riscos e limitações' do README.md: o modelo NÃO deve ser usado como fonte teológica oficial, referência doutrinária, citação bíblica literal ou chatbot de conhecimento geral.

## Reproduzir do zero em uma pasta limpa

**Pergunta:** Uma pessoa com uma pasta limpa consegue reproduzir dados, treino, avaliação e demo? Registre o teste de reprodução e o que precisou ser corrigido.

**Resposta (Nova IA — MiniGPT Bíblico):**
Todo o ambiente e pipeline podem ser reproduzidos seguindo o README.md: criação do .venv, 'pip install -r requirements.txt', 'python baixar_dados.py', 'python baseline.py', 'python treinar.py' (ou 'dvc repro'), 'python registrar_mlflow.py' e 'uvicorn app:app --port 8000'. O controle de sementes (seed=42) e a inclusão do vocabulário no checkpoint asseguram reprodutibilidade entre treino e inferência.

## Entregáveis finais e evidências

**Pergunta:** Quais artefatos finais já estão prontos e quais ainda faltam? Inclua links ou caminhos quando existirem.

**Resposta (Nova IA — MiniGPT Bíblico):**
Artefatos prontos na pasta do projeto: código modular completo (baixar_dados.py, tokenizador.py, baseline.py, modelo.py, treinar.py, gerar.py, app.py, registrar_mlflow.py), checkpoint congelado (models/minigpt_biblico.pt), métricas (models/metricas_baseline.json e metricas_treino.json), curva (graficos/curva_loss.png), DVC (dados/letras-txt.zip.dvc, dvc.yaml, dvc.lock), MLflow (sqlite:///mlflow.db com 4 runs), Docker (Dockerfile, .dockerignore, docker-compose.yml) e README.md atualizado. Pendente apenas: criar pasta tests/ com pytest, executar o build com Docker Desktop aberto e realizar o push para o repositório remoto GitHub.

## Rubrica sugerida de avaliação — 100 pontos

**Pergunta:** Em quais critérios da rubrica o grupo já possui evidência concreta e quais ainda precisam ser fortalecidos?

**Resposta (Nova IA — MiniGPT Bíblico):**
Temos evidências concretas na maioria dos 100 pontos: Problema/nicho (Canvas e UI), Dados (5 Vs, limpeza, 4.341 obras), Baseline (PPL 178.08), Rede em PyTorch do zero (3.15M params, forward/backward/AdamW), Experimentos (curvas, checkpoint passo 10.640, análise de erros, PPL 45.70), MLOps (DVC, MLflow com 4 runs, API FastAPI, Dockerfile, README com Riscos e limitações). Pontos a reforçar antes da entrega final: suíte pytest e push remoto no GitHub.

## Perguntas para a defesa técnica

**Pergunta:** Quais decisões técnicas o grupo considera mais importantes para defender oralmente e quais evidências sustentam essas decisões?

**Resposta (Nova IA — MiniGPT Bíblico):**
Decisões centrais sustentadas por evidências: (1) Tokenização por palavras com '\n' e corte freq_min=5 (|V|=7.143) para capturar versos em T=48 na CPU; (2) Transformer Causal L=4, d=192, h=6 com Pre-LayerNorm, GELU e weight tying reduzindo a perplexidade em -74,34% frente ao Baseline Bigrama; (3) Seleção do checkpoint do passo 10.640 (val_loss=3.8221) para barrar o overfitting visto até o passo 14.000 (val_loss=3.9191); (4) Decodificação guiada por métrica (min_palavras_linha=4), bloqueio de trigrama/pontuação e bônus de rima para resolver falhas reais de geração.

## Checklist mestre

**Pergunta:** Quais itens do checklist mestre ainda impedem a entrega final e qual é o plano para resolvê-los?

**Resposta (Nova IA — MiniGPT Bíblico):**
Itens pendentes para fechar 100% do Checklist Mestre: (1) Criar testes automatizados pytest em tests/ (shapes, backward e API); (2) Abrir o Docker Desktop para rodar e testar 'docker build' e 'docker run' no /health; (3) Realizar commit e push do repositório local para o GitHub (https://github.com/ismael0800/IA_BIBLICA.git); (4) Como refinamento metodológico futuro da Trilha E, ajustar o vocabulário exclusivamente nos 90% de treino e manter um 3º split de teste congelado em disco.
