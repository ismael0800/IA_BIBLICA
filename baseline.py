import json
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizador import separar_tokens, construir_vocabulario, codificar, decodificar

# Baseline simples: Modelo de Bigrama por palavras (olha apenas 1 token anterior, sem Transformer)
# Serve como linha de base para comprovar o ganho da arquitetura MiniGPT.


class ModeloBigrama(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.tabela = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx):
        return self.tabela(idx)


def treinar_baseline():
    torch.manual_seed(42)
    torch.set_num_threads(10)
    caminho_dados = os.path.join("dados", "acervo_cristao_completo.txt")

    with open(caminho_dados, "r", encoding="utf-8") as f:
        text = f.read()

    tokens = separar_tokens(text)
    vocab, stoi, itos = construir_vocabulario(tokens, freq_min=5)
    vocab_size = len(vocab)

    data = torch.tensor(codificar(text, stoi), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

    T = 48
    batch_size = 32

    def get_batch(split):
        source = train_data if split == "train" else val_data
        starts = torch.randint(0, len(source) - T - 1, (batch_size,))
        X = torch.stack([source[i:i + T] for i in starts])
        Y = torch.stack([source[i + 1:i + T + 1] for i in starts])
        return X, Y

    model = ModeloBigrama(vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-2)
    loss_fn = nn.CrossEntropyLoss()

    print(f"Treinando Baseline Bigrama (|V| = {vocab_size} palavras)...")
    for step in range(800):
        X, Y = get_batch("train")
        logits = model(X)
        loss = loss_fn(logits.reshape(-1, vocab_size), Y.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Avaliacao na validacao
    model.eval()
    with torch.no_grad():
        val_losses = []
        for _ in range(40):
            Xv, Yv = get_batch("val")
            lv = loss_fn(model(Xv).reshape(-1, vocab_size), Yv.reshape(-1))
            val_losses.append(lv.item())
        val_loss = sum(val_losses) / len(val_losses)
        perplexidade = math.exp(val_loss)

        # Gera amostra pequena do baseline
        idx = torch.tensor([codificar("O Senhor é", stoi)], dtype=torch.long)
        unk_id = stoi["<unk>"]
        for _ in range(40):
            logits = model(idx[:, -1:])[:, -1, :]
            logits[:, unk_id] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        amostra = decodificar(idx[0].tolist(), itos)

    os.makedirs("models", exist_ok=True)
    resultado = {
        "modelo": "Baseline Bigrama (palavras)",
        "vocab_size": vocab_size,
        "val_loss": round(val_loss, 4),
        "perplexidade": round(perplexidade, 2),
        "amostra": amostra,
    }
    with open(os.path.join("models", "metricas_baseline.json"), "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=2)

    try:
        import mlflow
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("MiniGPT-Poesias-Biblicas")
        with mlflow.start_run(run_name="baseline-bigrama"):
            mlflow.log_params({
                "modelo": "BaselineBigrama",
                "vocab_size": vocab_size,
                "T": T,
                "batch_size": batch_size,
                "lr": 2e-2,
                "steps": 800,
                "seed": 42,
            })
            mlflow.log_metrics({
                "val_loss": round(val_loss, 4),
                "perplexidade": round(perplexidade, 2),
            })
            mlflow.log_artifact(os.path.join("models", "metricas_baseline.json"))
    except ImportError:
        pass

    print(f"Baseline concluido -> Val Loss: {val_loss:.4f} | Perplexidade: {perplexidade:.2f}")
    print("Exemplo gerado pelo Baseline:")
    print(amostra)


if __name__ == "__main__":
    treinar_baseline()
