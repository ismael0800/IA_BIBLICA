import re
from collections import Counter

# Tokenizador simples por palavras e pontuacao usando apenas Python puro (regex)
PADRAO_TOKEN = re.compile(r"\n|[A-Za-zÀ-ÿ0-9\-]+|[^\w\s]")
PONTUACAO_COLADA_ESQ = {".", ",", ";", ":", "!", "?", ")", "]"}
PONTUACAO_COLADA_DIR = {"(", "["}


def separar_tokens(texto):
    """Divide o texto em palavras, sinais de pontuacao e quebras de linha."""
    return PADRAO_TOKEN.findall(texto)


def construir_vocabulario(tokens, freq_min=2):
    """Cria a lista de tokens e os dicionarios stoi (texto->id) e itos (id->texto)."""
    contagem = Counter(tokens)
    vocab = ["<unk>"] + sorted([t for t, f in contagem.items() if f >= freq_min])
    stoi = {tok: i for i, tok in enumerate(vocab)}
    itos = {i: tok for i, tok in enumerate(vocab)}
    return vocab, stoi, itos


def codificar(texto, stoi):
    """Converte um texto em lista de IDs numericos."""
    unk_id = stoi["<unk>"]
    return [stoi.get(tok, unk_id) for tok in separar_tokens(texto)]


def formatar_estrofes(texto, versos_por_estrofe=4):
    """Agrupa os versos em estrofes harmoniosas de 4 versos, separadas por uma linha em branco."""
    linhas = [l.strip() for l in texto.splitlines() if l.strip()]
    if not linhas:
        return ""
    estrofes = []
    for i in range(0, len(linhas), versos_por_estrofe):
        bloco = linhas[i : i + versos_por_estrofe]
        estrofes.append("\n".join(bloco))
    return "\n\n".join(estrofes)


def decodificar(ids, itos, cortar_frase_final=False, agrupar_estrofes=True):
    """Reconstroi o texto legivel a partir da lista de IDs."""
    tokens = [itos[i] for i in ids]
    saida = []
    for tok in tokens:
        if tok == "<unk>":
            continue
        if tok == "\n":
            saida.append("\n")
        elif not saida or saida[-1].endswith("\n") or saida[-1] in PONTUACAO_COLADA_DIR:
            saida.append(tok)
        elif tok in PONTUACAO_COLADA_ESQ:
            saida.append(tok)
        else:
            saida.append(" " + tok)

    texto = "".join(saida).strip()

    # Limpa quebras de linha excessivas
    texto = re.sub(r"\n{2,}", "\n", texto)

    # Termina no ultimo ponto ou verso completo para nao cortar a estrofe pela metade
    if cortar_frase_final:
        ultimo_ponto = max(texto.rfind("."), texto.rfind("!"), texto.rfind("?"))
        if ultimo_ponto > len(texto) * 0.45:
            texto = texto[:ultimo_ponto + 1]
        else:
            ultimo_verso = texto.rfind("\n")
            if ultimo_verso > len(texto) * 0.45:
                texto = texto[:ultimo_verso].strip()

    if agrupar_estrofes:
        texto = formatar_estrofes(texto, versos_por_estrofe=4)

    return texto
