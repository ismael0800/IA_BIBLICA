import json
import os
import time
import torch
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel

from modelo import MiniGPT, generate, construir_mapa_rimas
from tokenizador import separar_tokens, codificar, decodificar

app = FastAPI(title="MiniGPT - Compositor de Poesias e Hinos Bíblicos")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
stoi = {}
itos = {}
mapa_rimas = {}
info_modelo = {}
ignorar_penalidade = []


def carregar_tudo():
    global model, stoi, itos, mapa_rimas, info_modelo, ignorar_penalidade
    caminho = os.path.join("models", "minigpt_biblico.pt")
    if not os.path.exists(caminho):
        return

    ckpt = torch.load(caminho, map_location=device, weights_only=False)
    model = MiniGPT(
        vocab_size=ckpt["vocab_size"],
        d=ckpt["d"],
        T=ckpt["T"],
        L=ckpt["L"],
        h=ckpt["h"],
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    vocab = ckpt["vocab"]
    stoi = {tok: i for i, tok in enumerate(vocab)}
    itos = {i: tok for i, tok in enumerate(vocab)}
    mapa_rimas = construir_mapa_rimas(vocab, stoi)

    stopwords_comuns = {",", ".", ";", ":", "\n", "e", "de", "a", "o", "que", "do", "da", "em", "os", "as", "no", "na", "por", "com"}
    ignorar_penalidade = [stoi[w] for w in stopwords_comuns if w in stoi]

    info_modelo = {
        "vocab_size": ckpt["vocab_size"],
        "d": ckpt["d"],
        "T": ckpt["T"],
        "L": ckpt["L"],
        "h": ckpt["h"],
        "num_params": ckpt["num_params"],
        "val_loss": round(ckpt["best_val_loss"], 4),
        "perplexidade": round(ckpt["best_perplexidade"], 2),
    }


carregar_tudo()


ABERTURAS_TEMATICAS = {
    "sol": "O sol da justiça que brilha sobre nós",
    "cruz": "Na cruz do Calvário, Jesus me salvou",
    "amor": "O Teu amor me alcançou, Senhor",
    "paz": "A paz que excede todo o entendimento",
    "mar": "Ainda que o mar se revolte e barafunde",
    "chuva": "Chuvas de graça derrama sobre nós",
    "luz": "Tua luz dissipa as trevas em meu viver",
    "sangue": "Pelo sangue derramado na cruz do Calvário",
    "vida": "Toda a minha vida entrego em Teu altar",
    "vento": "Como um vento impetuoso sopra neste lugar",
    "fogo": "O fogo do Teu Santo Espírito nos queima",
    "esperança": "A minha viva esperança está em Ti",
    "gratidão": "Com gratidão no coração Te louvo",
    "família": "Abençoa, Senhor, a minha família e o meu lar",
    "mãos": "Levanto minhas mãos para Te adorar",
    "coração": "Cria em mim, ó Deus, um coração puro",
    "fé": "Pela fé contemplo as promessas do Senhor",
    "graça": "Tua graça me basta em todo o meu viver",
    "salvação": "A salvação que encontramos em Cristo",
    "glória": "A Tua glória enche todo este lugar",
    "cura": "O Senhor é o Deus que cura as feridas",
    "alegria": "A alegria do Senhor é a nossa força",
    "jesus": "Jesus, o autor e consumador da nossa fé",
    "cristo": "Cristo, o Cordeiro de Deus que tira o pecado do mundo",
    "deus": "Deus soberano, digno de todo louvor e adoração",
    "espirito": "Santo Espírito de Deus, sopra sobre este lugar",
    "noite": "Mesmo na noite mais escura, Tua luz nos guia",
    "dia": "Este é o dia que fez o Senhor, nos alegraremos",
    "rocha": "O Senhor é a minha rocha, refúgio e fortaleza",
    "ceu": "Os céus proclamam a glória do Altíssimo",
    "ceus": "Os céus proclamam a glória do Altíssimo",
    "rio": "Há um rio cujas correntes alegram a cidade de Deus",
    "aguas": "Junto às águas tranquilas o Senhor nos conduz",
    "pastor": "O Senhor é o meu pastor e nada me faltará",
    "vitoria": "A vitória pertence ao Senhor nosso Deus",
    "bencao": "Derrama Tuas bênçãos sem medida, Senhor",
    "perdao": "O Teu perdão restaura a minha alma",
    "misericordia": "As misericórdias do Senhor se renovam a cada manhã",
    "senhor": "Grande e maravilhoso és Tu, Senhor Todo-Poderoso",
    "caminho": "Tu és o caminho, a verdade e a vida",
    "amigo": "Jesus é o amigo fiel que nunca falha",
    "louvor": "Entrarei em Tua presença com cânticos de louvor",
    "forca": "O Senhor é a minha força e o meu escudo",
    "presenca": "Na Tua presença encontramos refúgio e paz",
    "aleluia": "Aleluia ao Cordeiro de Deus que venceu",
    "santo": "Santo, Santo, Santo é o Senhor dos Exércitos",
    "trono": "Diante do Teu trono nos prostramos em adoração",
    "reino": "Venha o Teu Reino sobre nós, Senhor",
    "altar": "No Teu altar coloco toda a minha adoração",
    "promessa": "Fiel é o Senhor para cumprir cada promessa",
}


def montar_abertura_tematica(termo: str) -> str:
    t = termo.strip().lower()
    if t in ABERTURAS_TEMATICAS:
        return ABERTURAS_TEMATICAS[t]
    
    femininas = ("a", "ção", "são", "dade", "ez", "ice", "gem")
    artigo = "A" if any(t.endswith(suf) for suf in femininas) else "O"
    return f"{artigo} {t} que vem do Senhor transforma o meu viver"


class PedidoGeracao(BaseModel):
    prompt: str = "Grande é o Senhor"
    tamanho: int = 50
    temperatura: float = 0.55
    rima: bool = True
    modo: str = "frase"


@app.post("/gerar")
def api_gerar(pedido: PedidoGeracao):
    if model is None:
        return {"erro": "Checkpoint do modelo não encontrado no diretório models/."}

    t0 = time.time()
    prompt_bruto = pedido.prompt.strip() if pedido.prompt else "Grande é o Senhor"
    modo = pedido.modo.lower() if pedido.modo else "frase"

    if modo == "tema" or (modo == "auto" and len(prompt_bruto.split()) == 1 and prompt_bruto.lower() in ABERTURAS_TEMATICAS):
        termo = prompt_bruto.lower()
        prompt_efetivo = montar_abertura_tematica(termo)
    else:
        prompt_efetivo = prompt_bruto[:1].upper() + prompt_bruto[1:]

    tokens_prompt = separar_tokens(prompt_efetivo)
    palavras_desconhecidas = [p for p in tokens_prompt if p not in stoi and p not in {"\n", " "}]

    ids = codificar(prompt_efetivo, stoi)
    if not ids:
        ids = [stoi.get("O", 1)]

    tamanho = max(15, min(pedido.tamanho, 120))
    temperatura = max(0.3, min(pedido.temperatura, 1.4))
    unk_id = stoi.get("<unk>", 0)

    top_k_ajustado = 6 if temperatura <= 0.8 else 8
    top_p_ajustado = 0.85 if temperatura <= 0.8 else 0.90
    bonus_rima = 2.5 if pedido.rima else 0.0

    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = generate(
        model,
        idx,
        max_new_tokens=tamanho,
        temperatura=temperatura,
        top_k=top_k_ajustado,
        top_p=top_p_ajustado,
        bloquear_repeticao_ngram=3,
        bloquear_id=unk_id,
        penalidade_repeticao=1.18,
        ignorar_penalidade=ignorar_penalidade,
        newline_id=stoi.get("\n"),
        bonus_rima=bonus_rima,
        mapa_rimas=mapa_rimas,
        itos=itos,
        min_palavras_linha=4,
        max_palavras_linha=8,
    )
    texto_gerado = decodificar(out[0].tolist(), itos, cortar_frase_final=True)
    tempo_ms = round((time.time() - t0) * 1000, 1)

    return {
        "prompt": prompt_bruto,
        "prompt_efetivo": prompt_efetivo,
        "modo": modo,
        "texto": texto_gerado,
        "temperatura": temperatura,
        "tamanho": tamanho,
        "palavras_desconhecidas": palavras_desconhecidas,
        "metricas": {
            "tempo_ms": tempo_ms,
            "tokens_gerados": tamanho,
            "caracteres": len(texto_gerado),
            "perplexidade": info_modelo.get("perplexidade", 45.70),
            "val_loss": info_modelo.get("val_loss", 3.8221),
        },
    }


@app.get("/health")
def health():
    return {
        "status": "ok" if model is not None else "erro",
        "modelo": "minigpt_biblico.pt",
        "carregado": model is not None,
        "info": info_modelo,
    }


@app.get("/metricas")
def api_metricas():
    baseline = {}
    treino = {}
    caminho_base = os.path.join("models", "metricas_baseline.json")
    caminho_treino = os.path.join("models", "metricas_treino.json")

    if os.path.exists(caminho_base):
        with open(caminho_base, "r", encoding="utf-8") as f:
            baseline = json.load(f)

    if os.path.exists(caminho_treino):
        with open(caminho_treino, "r", encoding="utf-8") as f:
            treino = json.load(f)

    return {"baseline": baseline, "minigpt": treino, "info": info_modelo}


@app.get("/grafico-loss")
def api_grafico():
    caminho = os.path.join("graficos", "curva_loss.png")
    if os.path.exists(caminho):
        return FileResponse(caminho, media_type="image/png")
    return {"erro": "Arquivo de gráfico não encontrado."}


@app.get("/", response_class=HTMLResponse)
def pagina_inicial():
    html = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Compositor de Poesias e Hinos Bíblicos — MiniGPT</title>
  <style>
    :root {
      --primary: #1b365d;
      --primary-dark: #12243f;
      --accent: #2b5c8f;
      --bg: #f4f6f9;
      --card: #ffffff;
      --border: #d0d7de;
      --text: #1f2328;
      --muted: #656d76;
      --success: #1a7f37;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background-color: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 30px 15px;
    }

    .container {
      max-width: 760px;
      margin: 0 auto;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
      padding: 28px 32px;
    }

    header {
      border-bottom: 1px solid var(--border);
      padding-bottom: 16px;
      margin-bottom: 22px;
    }

    h1 {
      font-size: 22px;
      font-weight: 700;
      color: var(--primary);
      margin-bottom: 4px;
    }

    .subtitulo {
      font-size: 13px;
      color: var(--muted);
    }

    .modo-selector {
      display: flex;
      gap: 12px;
      margin-bottom: 18px;
      background: #f6f8fa;
      padding: 8px 12px;
      border-radius: 6px;
      border: 1px solid var(--border);
      align-items: center;
    }

    .modo-label {
      font-size: 13px;
      font-weight: 600;
      color: var(--text);
      margin-right: 4px;
    }

    .modo-option {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 13px;
      cursor: pointer;
      color: var(--text);
    }

    .campo {
      margin-bottom: 16px;
    }

    label {
      display: block;
      font-size: 13px;
      font-weight: 600;
      margin-bottom: 6px;
      color: var(--text);
    }

    input[type="text"] {
      width: 100%;
      padding: 10px 12px;
      font-size: 15px;
      border: 1px solid var(--border);
      border-radius: 5px;
      outline: none;
      transition: border-color 0.15s ease;
    }

    input[type="text"]:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 2px rgba(43, 92, 143, 0.15);
    }

    .sugestoes {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 8px;
      align-items: center;
      font-size: 12px;
      color: var(--muted);
    }

    .btn-sugestao {
      background: #f6f8fa;
      border: 1px solid var(--border);
      color: var(--text);
      padding: 4px 10px;
      border-radius: 4px;
      font-size: 12px;
      cursor: pointer;
      transition: background 0.1s ease;
    }

    .btn-sugestao:hover {
      background: #eaeef2;
    }

    .grid-controles {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      margin-bottom: 16px;
    }

    @media (max-width: 580px) {
      .grid-controles {
        grid-template-columns: 1fr;
      }
    }

    input[type="number"] {
      width: 100%;
      padding: 8px 10px;
      font-size: 14px;
      border: 1px solid var(--border);
      border-radius: 5px;
      outline: none;
    }

    input[type="range"] {
      width: 100%;
      margin-top: 8px;
    }

    .rima-box {
      margin-bottom: 20px;
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 13px;
      color: var(--text);
    }

    .btn-gerar {
      background-color: var(--primary);
      color: #ffffff;
      border: none;
      padding: 11px 24px;
      font-size: 14px;
      font-weight: 600;
      border-radius: 5px;
      cursor: pointer;
      transition: background 0.15s ease;
      width: 100%;
    }

    .btn-gerar:hover {
      background-color: var(--primary-dark);
    }

    .btn-gerar:disabled {
      background-color: #8c959f;
      cursor: not-allowed;
    }

    .area-saida {
      margin-top: 24px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #ffffff;
      overflow: hidden;
    }

    .saida-header {
      padding: 10px 14px;
      background: #f6f8fa;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
    }

    .btn-copiar {
      background: #ffffff;
      border: 1px solid var(--border);
      padding: 3px 9px;
      font-size: 11px;
      border-radius: 4px;
      cursor: pointer;
      color: var(--text);
    }

    .btn-copiar:hover {
      background: #f6f8fa;
    }

    .poesia-texto {
      padding: 20px 22px;
      font-family: Georgia, "Times New Roman", serif;
      font-size: 16px;
      line-height: 1.6;
      color: #1a1a1a;
      white-space: pre-wrap;
      min-height: 140px;
    }

    .saida-footer {
      padding: 8px 14px;
      background: #f6f8fa;
      border-top: 1px solid var(--border);
      font-size: 11px;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 6px;
    }

    hr {
      border: none;
      border-top: 1px solid var(--border);
      margin: 28px 0 20px 0;
    }

    h2 {
      font-size: 15px;
      font-weight: 700;
      color: var(--primary);
      margin-bottom: 10px;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      margin-bottom: 18px;
    }

    th, td {
      border: 1px solid var(--border);
      padding: 8px 12px;
      text-align: left;
    }

    th {
      background-color: #f6f8fa;
      font-weight: 600;
      color: var(--text);
    }

    .grafico-loss {
      max-width: 100%;
      border: 1px solid var(--border);
      border-radius: 4px;
      margin-top: 6px;
      margin-bottom: 16px;
    }

    footer {
      margin-top: 18px;
      font-size: 12px;
      color: var(--muted);
      text-align: center;
      line-height: 1.4;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Compositor de Poesias e Hinos Bíblicos</h1>
      <div class="subtitulo">
        Modelo de Linguagem Autoregressivo Transformer treinado do zero em PyTorch (Projeto Integrador de Deep Learning)
      </div>
    </header>

    <!-- SELETOR DE MODO -->
    <div class="modo-selector">
      <span class="modo-label">Modo:</span>
      <label class="modo-option">
        <input type="radio" name="modo" value="frase" checked onchange="trocarModo(this.value)">
        <span>Início de Verso (Continuação literal)</span>
      </label>
      <label class="modo-option">
        <input type="radio" name="modo" value="tema" onchange="trocarModo(this.value)">
        <span>Tema / Inspiração (Por assunto)</span>
      </label>
    </div>

    <!-- CAMPO DE PROMPT -->
    <div class="campo">
      <label for="prompt" id="lbl-prompt">Digite o início do verso:</label>
      <input type="text" id="prompt" value="Grande é o Senhor" placeholder="Ex: Grande é o Senhor...">
      <div class="sugestoes" id="bloco-sugestoes">
        <span>Sugestões:</span>
        <span id="lista-sugestoes">
          <button class="btn-sugestao" onclick="escolherSugestao('Grande é o Senhor')">Grande é o Senhor</button>
          <button class="btn-sugestao" onclick="escolherSugestao('Porque Ele vive')">Porque Ele vive</button>
          <button class="btn-sugestao" onclick="escolherSugestao('Nas asas da alvorada')">Nas asas da alvorada</button>
          <button class="btn-sugestao" onclick="escolherSugestao('Na cruz do Calvário')">Na cruz do Calvário</button>
        </span>
      </div>
    </div>

    <!-- CONTROLES -->
    <div class="grid-controles">
      <div>
        <label for="tamanho">Tokens a gerar: <span id="tokens-desc" style="font-weight:normal; color:var(--muted);">(50 ≈ 2 a 3 estrofes)</span></label>
        <input type="number" id="tamanho" value="50" min="20" max="100" onchange="atualizarDescTokens(this.value)">
      </div>
      <div>
        <label for="temperatura">Temperatura (Criatividade): <strong id="val-temp">0.55</strong></label>
        <input type="range" id="temperatura" min="0.3" max="0.9" step="0.05" value="0.55" oninput="atualizarTemp(this.value)">
      </div>
    </div>

    <div class="rima-box">
      <input type="checkbox" id="chk-rima" checked style="cursor:pointer; width:15px; height:15px;">
      <label for="chk-rima" style="margin:0; cursor:pointer; font-weight:normal;">
        Harmonizar rimas poéticas nas estrofes (-or, -ão, -ar, -ento)
      </label>
    </div>

    <button class="btn-gerar" id="btn-gerar" onclick="gerarPoesia()">Gerar Poesia / Hino</button>

    <!-- SAÍDA DO TEXTO -->
    <div class="area-saida">
      <div class="saida-header">
        <span>Texto Gerado pelo Modelo</span>
        <button class="btn-copiar" onclick="copiarPoesia()">Copiar</button>
      </div>
      <div class="poesia-texto" id="saida">Clique em "Gerar Poesia / Hino" para compor.</div>
      <div class="saida-footer" id="saida-footer" style="display:none;"></div>
    </div>

    <hr>

    <!-- CRITÉRIOS DE AVALIAÇÃO ACADÊMICA -->
    <h2>Avaliação do Modelo e Métricas Experimentais</h2>
    <table>
      <thead>
        <tr>
          <th>Modelo</th>
          <th>Arquitetura</th>
          <th>Val Loss</th>
          <th>Perplexidade (PPL)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Baseline</td>
          <td>Bigrama Estatístico (N-grama sem atenção)</td>
          <td id="base-loss">5.1823</td>
          <td id="base-ppl">178.08</td>
        </tr>
        <tr>
          <td><strong>MiniGPT (Proposto)</strong></td>
          <td id="gpt-arq">Transformer Decoder (L=4, h=6, d=192, 3.15M parâmetros)</td>
          <td><strong id="gpt-loss">3.8221</strong></td>
          <td><strong id="gpt-ppl" style="color:var(--success);">45.70</strong></td>
        </tr>
      </tbody>
    </table>

    <h2>Curva de Aprendizado (Loss)</h2>
    <img src="/grafico-loss" alt="Curva de Loss do Treinamento" class="grafico-loss" onerror="this.style.display='none'">

    <footer>
      Acervo de treino: 4.341 obras (Harpa Cristã, Cantor Cristão, Gospel contemporâneo e Salmos — 851.483 tokens).
      <br>
      Implementação 100% nativa em PyTorch para a disciplina de Redes Neurais e Deep Learning.
    </footer>
  </div>

  <script>
    function trocarModo(modo) {
      const lbl = document.getElementById("lbl-prompt");
      const inp = document.getElementById("prompt");
      const lista = document.getElementById("lista-sugestoes");
      if (modo === "tema") {
        if (lbl) lbl.textContent = "Digite uma palavra ou tema:";
        if (inp) {
          inp.placeholder = "Ex: Cruz, Sol, Paz, Amor, Esperança, Fé...";
          inp.value = "Cruz";
        }
        if (lista) {
          lista.innerHTML = `
            <button class="btn-sugestao" onclick="escolherSugestao('Cruz')">Cruz</button>
            <button class="btn-sugestao" onclick="escolherSugestao('Sol')">Sol</button>
            <button class="btn-sugestao" onclick="escolherSugestao('Paz')">Paz</button>
            <button class="btn-sugestao" onclick="escolherSugestao('Amor')">Amor</button>
            <button class="btn-sugestao" onclick="escolherSugestao('Graça')">Graça</button>
            <button class="btn-sugestao" onclick="escolherSugestao('Esperança')">Esperança</button>
          `;
        }
      } else {
        if (lbl) lbl.textContent = "Digite o início do verso:";
        if (inp) {
          inp.placeholder = "Ex: Grande é o Senhor...";
          inp.value = "Grande é o Senhor";
        }
        if (lista) {
          lista.innerHTML = `
            <button class="btn-sugestao" onclick="escolherSugestao('Grande é o Senhor')">Grande é o Senhor</button>
            <button class="btn-sugestao" onclick="escolherSugestao('Porque Ele vive')">Porque Ele vive</button>
            <button class="btn-sugestao" onclick="escolherSugestao('Nas asas da alvorada')">Nas asas da alvorada</button>
            <button class="btn-sugestao" onclick="escolherSugestao('Na cruz do Calvário')">Na cruz do Calvário</button>
          `;
        }
      }
    }

    function escolherSugestao(texto) {
      const inp = document.getElementById("prompt");
      if (inp) inp.value = texto;
    }

    function atualizarTemp(val) {
      const el = document.getElementById("val-temp");
      if (el) el.textContent = parseFloat(val).toFixed(2);
    }

    function atualizarDescTokens(val) {
      const el = document.getElementById("tokens-desc");
      const num = parseInt(val) || 50;
      if (el) {
        if (num <= 35) el.textContent = "(1 a 2 estrofes)";
        else if (num <= 65) el.textContent = "(2 a 3 estrofes)";
        else el.textContent = "(3 a 4 estrofes)";
      }
    }

    function copiarPoesia() {
      const saida = document.getElementById("saida");
      if (saida && saida.textContent) {
        navigator.clipboard.writeText(saida.textContent).then(() => {
          const btn = document.querySelector(".btn-copiar");
          if (btn) {
            btn.textContent = "Copiado!";
            setTimeout(() => { btn.textContent = "Copiar"; }, 1500);
          }
        });
      }
    }

    async function gerarPoesia() {
      const btn = document.getElementById("btn-gerar");
      const saida = document.getElementById("saida");
      const footer = document.getElementById("saida-footer");
      const elPrompt = document.getElementById("prompt");
      const elTamanho = document.getElementById("tamanho");
      const elTemp = document.getElementById("temperatura");
      const elModo = document.querySelector('input[name="modo"]:checked');
      const chkRima = document.getElementById("chk-rima");

      const prompt = elPrompt ? elPrompt.value.trim() : "Grande é o Senhor";
      const modo = elModo ? elModo.value : "frase";
      const tamanho = elTamanho ? (parseInt(elTamanho.value) || 50) : 50;
      const temperatura = elTemp ? (parseFloat(elTemp.value) || 0.55) : 0.55;
      const rima = chkRima ? chkRima.checked : true;

      if (btn) {
        btn.disabled = true;
        btn.textContent = "Compondo versos...";
      }
      if (saida) saida.textContent = "Gerando hino através das camadas do Transformer...";
      if (footer) footer.style.display = "none";

      try {
        const resp = await fetch("/gerar", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt, tamanho, temperatura, rima, modo })
        });
        const dados = await resp.json();

        if (dados.erro) {
          if (saida) saida.textContent = "Erro: " + dados.erro;
        } else {
          if (saida) saida.textContent = dados.texto;
          if (dados.metricas && footer) {
            footer.style.display = "flex";
            footer.innerHTML = `
              <span>Tempo de geração: <strong>${dados.metricas.tempo_ms} ms</strong></span>
              <span>Tokens: <strong>${dados.metricas.tokens_gerados}</strong> (${dados.metricas.caracteres} caracteres)</span>
              <span>Perplexidade: <strong>${dados.metricas.perplexidade}</strong> (Loss: ${dados.metricas.val_loss})</span>
            `;
          }
        }
      } catch (e) {
        if (saida) saida.textContent = "Erro ao conectar com o modelo. Verifique se o servidor está ativo.";
      } finally {
        if (btn) {
          btn.disabled = false;
          btn.textContent = "Gerar Poesia / Hino";
        }
      }
    }

    const inpPrompt = document.getElementById("prompt");
    if (inpPrompt) {
      inpPrompt.addEventListener("keydown", function(e) {
        if (e.key === "Enter") gerarPoesia();
      });
    }

    fetch("/metricas")
      .then(r => r.json())
      .then(d => {
        if (d.baseline && d.baseline.val_loss) {
          document.getElementById("base-loss").textContent = d.baseline.val_loss;
          document.getElementById("base-ppl").textContent = d.baseline.perplexidade;
        }
        if (d.minigpt && d.minigpt.best_val_loss) {
          document.getElementById("gpt-loss").textContent = d.minigpt.best_val_loss;
          document.getElementById("gpt-ppl").textContent = d.minigpt.best_perplexidade;
          document.getElementById("gpt-arq").textContent =
            "Transformer Decoder (L=" + d.minigpt.L + ", h=" + d.minigpt.h + ", d=" + d.minigpt.d + ", " +
            d.minigpt.num_params.toLocaleString("pt-BR") + " parâmetros)";
        }
      })
      .catch(() => {});
  </script>
</body>
</html>
"""
    return HTMLResponse(content=html)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
