import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    """Uma cabeca de atencao causal (Self-Attention)."""

    def __init__(self, d, head_dim, T, dropout=0.1):
        super().__init__()
        self.key = nn.Linear(d, head_dim, bias=False)
        self.query = nn.Linear(d, head_dim, bias=False)
        self.value = nn.Linear(d, head_dim, bias=False)

        # Mascara triangular inferior para impedir que o modelo veja tokens futuros
        mask = torch.tril(torch.ones(T, T))
        self.register_buffer("mask", mask)

        self.dropout = nn.Dropout(dropout)
        self.head_dim = head_dim

    def forward(self, x):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Produto escalar escalonado: (Q @ K^T) / sqrt(head_dim)
        scores = Q @ K.transpose(-2, -1)
        scores = scores / (self.head_dim ** 0.5)

        T_atual = x.size(1)
        mask = self.mask[:T_atual, :T_atual]
        scores = scores.masked_fill(mask == 0, float("-inf"))

        A = F.softmax(scores, dim=-1)
        A = self.dropout(A)

        out = A @ V
        return out


class MultiHeadAttention(nn.Module):
    """Aplica varias cabecas de atencao em paralelo e junta os resultados."""

    def __init__(self, d, h, T, dropout=0.1):
        super().__init__()
        assert d % h == 0, "d precisa ser divisivel por h"
        head_dim = d // h

        self.heads = nn.ModuleList([
            Head(d, head_dim, T, dropout) for _ in range(h)
        ])
        self.projection = nn.Linear(d, d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        saidas = [head(x) for head in self.heads]
        out = torch.cat(saidas, dim=-1)
        out = self.dropout(self.projection(out))
        return out


class FeedForward(nn.Module):
    """Rede neural densa aplicada em cada posicao depois da atencao."""

    def __init__(self, d, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Linear(4 * d, d),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Um bloco completo do Transformer (LayerNorm + Atencao + Residual + FFN)."""

    def __init__(self, d, h, T, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attention = MultiHeadAttention(d, h, T, dropout)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = FeedForward(d, dropout)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    """Arquitetura completa do MiniGPT (Transformer Decoder-only)."""

    def __init__(self, vocab_size, d, T, L, h, dropout=0.1):
        super().__init__()
        self.T = T
        self.token_embedding = nn.Embedding(vocab_size, d)
        self.position_embedding = nn.Embedding(T, d)

        self.blocks = nn.ModuleList([
            TransformerBlock(d, h, T, dropout) for _ in range(L)
        ])

        self.ln_final = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

        # Inicializacao padrao do GPT (evita logits gigantes no inicio do treino)
        self.apply(self._init_weights)

        # Compartilhamento de pesos (weight tying), tecnica classica do GPT
        self.lm_head.weight = self.token_embedding.weight

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        B, T_atual = idx.shape

        token_emb = self.token_embedding(idx)
        positions = torch.arange(T_atual, device=idx.device)
        position_emb = self.position_embedding(positions)

        x = token_emb + position_emb

        for block in self.blocks:
            x = block(x)

        x = self.ln_final(x)
        logits = self.lm_head(x)
        return logits


def extrair_sufixo_rima(palavra):
    """Identifica o sufixo sonoro/rima da palavra para orientacao poetica."""
    p = palavra.lower().strip(".,;:!?()[]\"'")
    if len(p) < 3:
        return None
    terminacoes = [
        "ação", "ações", "ento", "entes", "ade", "ades", "oso", "osa",
        "eza", "ez", "or", "ores", "ar", "er", "ir", "ão", "ões",
        "ia", "ias", "ei", "ou", "uz", "al", "ais", "el", "éis"
    ]
    for term in terminacoes:
        if p.endswith(term):
            return term
    return p[-2:] if len(p) >= 4 else None


def construir_mapa_rimas(vocab, stoi):
    """Mapeia cada sufixo sonoro para a lista de IDs de tokens correspondentes no vocabulario."""
    mapa = {}
    for tok in vocab:
        suf = extrair_sufixo_rima(tok)
        if suf:
            if suf not in mapa:
                mapa[suf] = []
            mapa[suf].append(stoi[tok])
    return mapa


@torch.no_grad()
def generate(
    model,
    idx,
    max_new_tokens,
    temperatura=0.6,
    top_k=8,
    top_p=0.85,
    bloquear_repeticao_ngram=3,
    bloquear_id=None,
    penalidade_repeticao=1.15,
    ignorar_penalidade=None,
    newline_id=None,
    bonus_rima=0.0,
    mapa_rimas=None,
    itos=None,
    min_palavras_linha=4,
    max_palavras_linha=8,
):
    """Gera novos tokens um por um de forma autorregressiva com amostragem por Nucleo (Top-P), bloqueio de repeticao e rima opcional."""
    model.eval()
    livres = set(ignorar_penalidade) if ignorar_penalidade else set()

    # Rastreamento de linhas e pontuacoes
    rimas_linhas = []
    palavras_linha_atual = []
    pontuacoes_ids = set()

    if itos is not None:
        sinais_pontuacao = {".", ",", "!", "?", ";", ":", '"', "'", "-", "—"}
        pontuacoes_ids = {tid for tid, tok in itos.items() if tok in sinais_pontuacao}
        pontuacoes_estranhas = {tid for tid, tok in itos.items() if tok in {";", ":", '"', "'", "-", "—"}}
        # Inicializa palavras_linha_atual com tokens do prompt inicial desde a ultima quebra de linha
        tokens_iniciais = [itos.get(tid, "") for tid in idx[0].tolist()]
        for t in reversed(tokens_iniciais):
            if t == "\n":
                break
            if t not in sinais_pontuacao and t != "\n" and t != "<unk>" and t.strip():
                palavras_linha_atual.insert(0, t)

    for _ in range(max_new_tokens):
        # Mantem somente os ultimos T tokens dentro da janela de contexto
        idx_cond = idx[:, -model.T:]

        logits = model(idx_cond)
        logits = logits[:, -1, :].clone()  # Pega apenas a ultima posicao

        # 1. Impede que o modelo gere o token <unk>, se informado
        if bloquear_id is not None:
            logits[:, bloquear_id] = float("-inf")

        # 2. Regras de Quebra de Linha (Métrica de Verso):
        # Impede quebras de linha consecutivas E impede quebras com menos de min_palavras_linha (evita palavras soltas na linha)
        if newline_id is not None:
            if idx.size(1) >= 1 and idx[0, -1].item() == newline_id:
                logits[:, newline_id] = float("-inf")
            elif len(palavras_linha_atual) < min_palavras_linha:
                logits[:, newline_id] = float("-inf")
            elif len(palavras_linha_atual) >= max_palavras_linha:
                # Estimula encerramento suave do verso quando ja atingiu tamanho poético adequado
                logits[:, newline_id] += 1.8

        # 3. Regras de Pontuação:
        # 3a. Uma nova linha/verso NUNCA pode começar com pontuação (evita versos começando com vírgula ou ponto)
        if len(palavras_linha_atual) == 0:
            for p_id in pontuacoes_ids:
                logits[:, p_id] = float("-inf")
        # 3b. Impede pontuação consecutiva (evita repetições monótonas como '..' ou ',,')
        elif idx.size(1) >= 1 and idx[0, -1].item() in pontuacoes_ids:
            for p_id in pontuacoes_ids:
                logits[:, p_id] = float("-inf")
        # 3c. Se o verso tem apenas 1 palavra, impede pontuações exóticas (;, :, ", ', -)
        elif len(palavras_linha_atual) <= 1:
            for p_id in pontuacoes_estranhas:
                logits[:, p_id] = float("-inf")

        # 4. Bloqueio de N-gramas repetidos (impede loops identicos como 'o que é o que' ou frases repetidas)
        if bloquear_repeticao_ngram is not None and bloquear_repeticao_ngram >= 2 and idx.size(1) >= bloquear_repeticao_ngram:
            n = bloquear_repeticao_ngram
            tokens_lista = idx[0].tolist()
            prefixo = tuple(tokens_lista[-(n - 1):])
            janela = tokens_lista[-50:]
            tam_j = len(janela)
            for i in range(tam_j - n + 1):
                if tuple(janela[i:i + n - 1]) == prefixo:
                    token_proibido = janela[i + n - 1]
                    logits[0, token_proibido] = float("-inf")

        # 5. Reduz levemente a chance de repetir palavras usadas recentemente (exceto preposicoes/pontuacoes)
        if penalidade_repeticao > 1.0:
            recentes = set(idx[0, -16:].tolist()) - livres
            for tok_id in recentes:
                if logits[0, tok_id] > 0:
                    logits[0, tok_id] /= penalidade_repeticao
                else:
                    logits[0, tok_id] *= penalidade_repeticao

        # 6. Decodificacao Guiada por Rimas (Rhyme-Aware Decoding)
        if bonus_rima > 0.0 and mapa_rimas and len(palavras_linha_atual) >= 4 and len(rimas_linhas) >= 1:
            alvo_suf = None
            if len(rimas_linhas) >= 2 and rimas_linhas[-2]:
                alvo_suf = rimas_linhas[-2]
            elif rimas_linhas[-1]:
                alvo_suf = rimas_linhas[-1]

            if alvo_suf and alvo_suf in mapa_rimas:
                for tok_rima in mapa_rimas[alvo_suf]:
                    if tok_rima not in livres:
                        logits[0, tok_rima] += bonus_rima

        # 7. Aplica a temperatura para controlar a criatividade
        logits = logits / max(temperatura, 1e-5)

        # 8. Filtro Top-K (corta a cauda longa com os k mais provaveis)
        if top_k is not None and top_k > 0:
            k = min(top_k, logits.size(-1))
            valores, _ = torch.topk(logits, k)
            limite = valores[:, [-1]]
            logits = torch.where(logits < limite, float("-inf"), logits)

        # 9. Filtro Top-P (Nucleus Sampling): seleciona dinamicamente a menor massa de probabilidade >= top_p
        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
            sorted_indices_to_remove[:, 0] = False

            indices_to_remove = torch.zeros_like(logits, dtype=torch.bool).scatter_(
                1, sorted_indices, sorted_indices_to_remove
            )
            logits = logits.masked_fill(indices_to_remove, float("-inf"))

        # 10. Amostragem probabilistica
        probs = F.softmax(logits, dim=-1)
        if torch.isnan(probs).any() or probs.sum() == 0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            next_token = torch.multinomial(probs, num_samples=1)

        tok_id = next_token.item()
        if itos is not None:
            tok_str = itos.get(tok_id, "")
            if tok_id == newline_id:
                suf_encontrado = None
                for p in reversed(palavras_linha_atual):
                    suf = extrair_sufixo_rima(p)
                    if suf:
                        suf_encontrado = suf
                        break
                rimas_linhas.append(suf_encontrado)
                palavras_linha_atual = []
            elif tok_id not in pontuacoes_ids and tok_id != newline_id and tok_str != "<unk>" and tok_str.strip():
                palavras_linha_atual.append(tok_str)

        idx = torch.cat([idx, next_token], dim=1)

    model.train()
    return idx
