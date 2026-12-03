import json
import os
import random
import re
import urllib.request
import zipfile

# URLs publicas no GitHub dos maiores acervos da musica e poesia crista em lingua portuguesa:
URL_HARPA = "https://raw.githubusercontent.com/DanielLiberato/Harpa-Crista-JSON-640-Hinos-Completa/main/harpa_crista_640_hinos.json"
URL_CANTOR = "https://raw.githubusercontent.com/DaanMoura/cantor-cristao-data/main/cantor_cristao.json"
URL_SALMOS = "https://raw.githubusercontent.com/thiagobodruk/biblia/master/json/acf.json"
ZIP_GOSPEL_URL = "https://github.com/damarals/letras/releases/latest/download/letras-txt.zip"

ARTISTAS_DESTAQUE = [
    "aline barros", "fernandinho", "gabriela rocha", "diante do trono", "morada",
    "casa worship", "isadora pompeo", "preto no branco", "nivea soares", "nívea soares",
    "thalles roberto", "anderson freire", "bruna karla", "cassiane", "damares",
    "eyshila", "kleber lucas", "comunidade evangelica", "asaph borba", "adhemar de campos",
    "trazendo a arca", "toque no altar", "voz da verdade", "projeto sola", "os arrais",
    "ministerio zoe", "ministério zoe", "fhop", "kemuel", "midian lima", "delino marçal",
    "sarah farias", "juliano son", "livres para adorar", "paulo cesar baruk",
    "fernanda brum", "regis danese", "davi sacer", "soraya moraes", "rose nascimento",
    "andre valadao", "andré valadão", "lauriete", "sergio lopes", "sérgio lopes",
    "padre marcelo", "padre fabio", "rosa de saron", "anjos de resgate", "elias silva",
    "shirley carvalhaes", "mattos nascimento", "giselli cristina", "mara lima",
    "gabriel guedes", "isaias saad", "laura souguellis", "central 3", "leandro borges"
]

VOCALIZACOES = {
    "oh", "ô", "ooh", "ouh", "ah", "uh", "uhu", "la", "lê", "le", "na",
    "yeh", "yeah", "ê", "hey", "woah", "uô", "uo", "yea", "nanana", "lalala",
    "shh", "hum", "humm", "ôô", "ôôô", "ooo"
}


def limpar_linha(l):
    l = l.strip()
    # Remove marcas de estrutura de cifra/gravação como [Coro], (Refrão), [2x], etc.
    l = re.sub(r"\[(coro|refrão|refrao|ponte|intro|ministração|ministracao|solo|final|bis|\d+x?)\]", "", l, flags=re.IGNORECASE)
    l = re.sub(r"\((coro|refrão|refrao|ponte|intro|ministração|ministracao|solo|final|bis|\d+x?)\)", "", l, flags=re.IGNORECASE)
    l = re.sub(r"^\d+\s*[\.\-\)]\s*", "", l)
    l = l.replace("’", "'").replace("‘", "'").replace("`", "'").replace("´", "'")
    l = l.replace("p’ra", "para").replace("p'ra", "para")
    l = l.replace("p’ro", "para o").replace("p'ro", "para o")
    l = re.sub(r"\s+", " ", l).strip()
    return l


def eh_linha_valida(linha):
    """Filtra linhas ruidosas: apenas vocalizacoes (ex: 'oh oh oh'), repeticoes monotonas ou vazias."""
    if not linha or len(linha) < 2:
        return False
    palavras = re.findall(r"[A-Za-zÀ-ÿ]+", linha.lower())
    if not palavras:
        return False
    # Descarta se todas as palavras forem interjeicoes / vocalizacoes
    if all(p in VOCALIZACOES or re.match(r"^(o+|ô+|a+|u+|e+|i+)$", p) for p in palavras):
        return False
    # Descarta linhas com 3 ou mais palavras identicas repetidas (ex: 'vem vem vem vem')
    if len(palavras) >= 3 and len(set(palavras)) == 1:
        return False
    return True


def limpar_estrofe(linhas):
    """Limpa e remove linhas duplicadas consecutivas dentro da estrofe."""
    resultado = []
    for l in linhas:
        l_limpa = limpar_linha(l)
        if eh_linha_valida(l_limpa):
            if not resultado or resultado[-1].lower() != l_limpa.lower():
                resultado.append(l_limpa)
    return resultado


def extrair_harpa():
    print("1/4. Extraindo Harpa Crista (640 hinos)...")
    req = urllib.request.Request(URL_HARPA, headers={"User-Agent": "Mozilla/5.0"})
    dados = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    hinos = [v for k, v in dados.items() if k != "-1" and isinstance(v, dict)]
    resultado = []
    for h in hinos:
        estrofes = []
        if "verses" in h and isinstance(h["verses"], dict):
            for _, vv in h["verses"].items():
                linhas = limpar_estrofe(re.split(r"<br\s*/?>", vv))
                if linhas:
                    estrofes.append("\n".join(linhas))
        if "coro" in h and h["coro"]:
            linhas_c = limpar_estrofe(re.split(r"<br\s*/?>", h["coro"]))
            if linhas_c:
                estrofes.append("\n".join(linhas_c))
        if estrofes:
            resultado.append("\n\n".join(estrofes))
    print(f"   -> {len(resultado)} hinos da Harpa extraidos e higienizados.")
    return resultado


def extrair_cantor_cristao():
    print("2/4. Extraindo Cantor Cristao (581 hinos e poesias sacras)...")
    req = urllib.request.Request(URL_CANTOR, headers={"User-Agent": "Mozilla/5.0"})
    dados = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    resultado = []
    for item in dados:
        lyrics = item.get("lyrics", "")
        if not lyrics:
            continue
        linhas = lyrics.splitlines()
        estrofes, atual = [], []
        for l in linhas:
            if re.search(r"\(\d{4}[-–]\d{4}\)", l) or re.search(r"^\d+\s*$", l):
                continue
            if not l.strip():
                linhas_limpas = limpar_estrofe(atual)
                if linhas_limpas:
                    estrofes.append("\n".join(linhas_limpas))
                atual = []
            else:
                atual.append(l)
        if atual:
            linhas_limpas = limpar_estrofe(atual)
            if linhas_limpas:
                estrofes.append("\n".join(linhas_limpas))
        if estrofes:
            resultado.append("\n\n".join(estrofes))
    print(f"   -> {len(resultado)} hinos do Cantor Cristao extraidos e higienizados.")
    return resultado


def extrair_salmos():
    print("3/4. Extraindo Salmos Poeticos da Biblia...")
    req = urllib.request.Request(URL_SALMOS, headers={"User-Agent": "Mozilla/5.0"})
    biblia = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8-sig"))
    salmos_item = next(l for l in biblia if l["abbrev"] == "sl")
    resultado = []
    for cap in salmos_item["chapters"]:
        versos = limpar_estrofe(cap)
        if versos:
            resultado.append("\n".join(versos))
    print(f"   -> {len(resultado)} Salmos extraidos.")
    return resultado


def extrair_gospel_contemporaneo():
    print("4/4. Extraindo Louvores Gospel Contemporaneos...")
    zip_path = os.path.join("dados", "letras-txt.zip")
    if not os.path.exists(zip_path):
        print("   Baixando acervo gospel (letras-txt.zip)...")
        urllib.request.urlretrieve(ZIP_GOSPEL_URL, zip_path)

    resultado = []
    with zipfile.ZipFile(zip_path, "r") as z:
        for name in z.namelist():
            nl = name.lower()
            if any(art in nl for art in ARTISTAS_DESTAQUE):
                content = z.read(name).decode("utf-8", errors="ignore")
                lines = content.splitlines()
                letra_linhas = lines[2:]
                while letra_linhas and not letra_linhas[0].strip():
                    letra_linhas.pop(0)

                versos_limpos = limpar_estrofe(letra_linhas)
                if versos_limpos:
                    letra = "\n".join(versos_limpos)
                    palavras = letra.split()
                    if 35 <= len(palavras) <= 350:
                        resultado.append(letra)
                        if len(resultado) >= 3000:
                            break

    print(f"   -> {len(resultado)} louvores contemporaneos consagrados extraidos e higienizados.")
    return resultado


def baixar_e_preparar():
    os.makedirs("dados", exist_ok=True)
    caminho_saida = os.path.join("dados", "acervo_cristao_completo.txt")

    harpa = extrair_harpa()
    cantor = extrair_cantor_cristao()
    salmos = extrair_salmos()
    gospel = extrair_gospel_contemporaneo()

    tudo = harpa + cantor + salmos + gospel
    print(f"\nTotal combinado de obras: {len(tudo):,} (Harpa + Cantor + Salmos + Gospel)")

    # Embaralha com semente deterministica para split sem vazamento
    random.Random(42).shuffle(tudo)
    texto_final = "\n\n".join(tudo).strip() + "\n"

    with open(caminho_saida, "w", encoding="utf-8") as f:
        f.write(texto_final)

    total_linhas = len([l for l in texto_final.splitlines() if l.strip()])
    print("-" * 60)
    print(f"Arquivo mestre salvo em: {caminho_saida}")
    print(f"Total de linhas de versos: {total_linhas:,}")
    print(f"Total de caracteres: {len(texto_final):,}")


if __name__ == "__main__":
    baixar_e_preparar()
