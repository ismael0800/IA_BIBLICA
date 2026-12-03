import argparse
import json
import math
import os
import time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from modelo import MiniGPT, generate, construir_mapa_rimas
from tokenizador import separar_tokens, construir_vocabulario, codificar, decodificar


def main():
    parser = argparse.ArgumentParser(description="Treinamento do MiniGPT")
    parser.add_argument("--steps", type=int, default=14000, help="Numero de passos de treinamento (14000 = ~2 horas)")
    parser.add_argument("--continuar", action="store_true", help="Continuar treinamento a partir do melhor checkpoint")
    parser.add_argument("--lr", type=float, default=None, help="Taxa de aprendizado")
    args = parser.parse_args()

    # Semente fixa para reproducao dos resultados
    torch.manual_seed(42)
    torch.set_num_threads(10)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device} (10 threads CPU)")

    # 1. Carregamento do Acervo Cristao Completo (Harpa + Cantor + Salmos + Gospel)
    caminho_dados = os.path.join("dados", "acervo_cristao_completo.txt")
    if not os.path.exists(caminho_dados):
        print("Arquivo de dados nao encontrado. Execute primeiro: python baixar_dados.py")
        return

    with open(caminho_dados, "r", encoding="utf-8") as f:
        text = f.read()

    # 2. Tokenizacao por palavras e construcao do vocabulario (Dataset Expandido de 4.341 obras)
    tokens = separar_tokens(text)
    vocab, stoi, itos = construir_vocabulario(tokens, freq_min=5)
    vocab_size = len(vocab)
    unk_id = stoi["<unk>"]
    mapa_rimas = construir_mapa_rimas(vocab, stoi)

    # Palavras e pontuacoes comuns que nao sofrem penalidade de repeticao
    stopwords_comuns = {",", ".", ";", ":", "\n", "e", "de", "a", "o", "que", "do", "da", "em", "os", "as", "no", "na", "por", "com", "pra"}
    ignorar_penalidade = [stoi[w] for w in stopwords_comuns if w in stoi]

    # 3. Conversao para tensor e divisao 90% treino / 10% validacao
    data = torch.tensor(codificar(text, stoi), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

    print(f"Vocabulario |V| = {vocab_size} tokens (palavras e pontuacao)")
    print(f"Tokens de treino: {len(train_data)} | Tokens de validacao: {len(val_data)}")

    # 4. Hiperparametros do MiniGPT (nivel de palavras - Modelo 4L Expandido)
    d = 192         # dimensao do embedding (expandido de 128)
    T = 48          # contexto de 48 palavras/pontuacao (~3 a 4 versos)
    L = 4           # 4 blocos Transformer (expandido de 3)
    h = 6           # 6 cabecas de atencao (192 / 6 = 32 dim por cabeca)
    dropout = 0.18  # regularizacao para treino estendido de 2 horas
    batch_size = 32
    max_steps = args.steps
    eval_interval = max(50, max_steps // 50)  # ~50 avaliacoes ao longo de 2h de treino

    if args.continuar:
        lr = args.lr if args.lr is not None else 4e-4
        eta_min = 4e-5
    else:
        lr = args.lr if args.lr is not None else 1.0e-3
        eta_min = 1.0e-4

    def get_batch(split):
        source = train_data if split == "train" else val_data
        starts = torch.randint(0, len(source) - T - 1, (batch_size,))
        X = torch.stack([source[i:i + T] for i in starts])
        Y = torch.stack([source[i + 1:i + T + 1] for i in starts])
        return X.to(device), Y.to(device)

    @torch.no_grad()
    def avaliar_loss(model, loss_fn, passos=30):
        model.eval()
        resultado = {}
        for split in ["train", "val"]:
            perdas = []
            for _ in range(passos):
                X, Y = get_batch(split)
                logits = model(X)
                loss = loss_fn(logits.reshape(-1, vocab_size), Y.reshape(-1))
                perdas.append(loss.item())
            resultado[split] = sum(perdas) / len(perdas)
        model.train()
        return resultado

    # 5. Instanciacao do modelo, loss e otimizador AdamW
    model = MiniGPT(
        vocab_size=vocab_size,
        d=d,
        T=T,
        L=L,
        h=h,
        dropout=dropout,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Total de parametros do MiniGPT: {num_params:,}")

    os.makedirs("models", exist_ok=True)
    os.makedirs("graficos", exist_ok=True)
    caminho_modelo = os.path.join("models", "minigpt_biblico.pt")
    melhor_val_loss = float("inf")

    if args.continuar and os.path.exists(caminho_modelo):
        ckpt = torch.load(caminho_modelo, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        melhor_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"Retomando treinamento a partir do checkpoint (Melhor Val Loss atual: {melhor_val_loss:.4f})")
        print(f"Taxa de aprendizado de refinamento: {lr} -> {eta_min}")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_steps, eta_min=eta_min
    )

    # 6. Loop de treinamento (Forward -> Loss -> Backward -> Step)
    historico_steps = []
    historico_train = []
    historico_val = []

    inicio = time.time()
    print("-" * 60)
    print(f"Iniciando treinamento ({max_steps} passos)...")

    for step in range(max_steps + 1):
        if step % eval_interval == 0:
            perdas = avaliar_loss(model, loss_fn)
            ppl = math.exp(perdas["val"])
            historico_steps.append(step)
            historico_train.append(perdas["train"])
            historico_val.append(perdas["val"])

            print(
                f"step {step:4d} | "
                f"train loss: {perdas['train']:.4f} | "
                f"val loss: {perdas['val']:.4f} | "
                f"perplexidade: {ppl:.2f}"
            )

            # Salva sempre o melhor checkpoint pela loss de validacao
            if perdas["val"] < melhor_val_loss:
                melhor_val_loss = perdas["val"]
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "vocab": vocab,
                        "vocab_size": vocab_size,
                        "d": d,
                        "T": T,
                        "L": L,
                        "h": h,
                        "dropout": dropout,
                        "best_val_loss": melhor_val_loss,
                        "best_perplexidade": math.exp(melhor_val_loss),
                        "num_params": num_params,
                        "step": step,
                    },
                    caminho_modelo,
                )

        if step == max_steps:
            break

        # Ciclo principal: Forward -> Loss -> Backward -> Atualizacao
        X, Y = get_batch("train")
        logits = model(X)
        loss = loss_fn(logits.reshape(-1, vocab_size), Y.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    tempo_total = time.time() - inicio
    print("-" * 60)
    print(f"Treino finalizado em {tempo_total:.1f}s")
    print(f"Melhor Val Loss: {melhor_val_loss:.4f} | Perplexidade: {math.exp(melhor_val_loss):.2f}")

    # Salva historico em JSON
    resumo = {
        "modelo": "MiniGPT (Transformer Decoder - Palavras)",
        "vocab_size": vocab_size,
        "d": d,
        "T": T,
        "L": L,
        "h": h,
        "num_params": num_params,
        "max_steps": max_steps,
        "tempo_segundos": round(tempo_total, 1),
        "best_val_loss": round(melhor_val_loss, 4),
        "best_perplexidade": round(math.exp(melhor_val_loss), 2),
        "steps": historico_steps,
        "train_loss": [round(v, 4) for v in historico_train],
        "val_loss": [round(v, 4) for v in historico_val],
    }
    with open(os.path.join("models", "metricas_treino.json"), "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2)

    # 7. Gera grafico simples da curva de perda
    plt.figure(figsize=(8, 4.5))
    plt.plot(historico_steps, historico_train, label="Treino (Loss)", marker="o")
    plt.plot(historico_steps, historico_val, label="Validacao (Loss)", marker="s")
    plt.title("Evolucao da Loss durante o Treinamento do MiniGPT (Poesias e Hinos Cristaos)")
    plt.xlabel("Passos (Steps)")
    plt.ylabel("Cross-Entropy Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join("graficos", "curva_loss.png"), dpi=120)
    plt.close()
    print("Grafico salvo em: graficos/curva_loss.png")

    try:
        import mlflow
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("MiniGPT-Poesias-Biblicas")
        with mlflow.start_run(run_name=f"minigpt-L{L}-d{d}-h{h}-{max_steps}steps"):
            mlflow.log_params({
                "modelo": "MiniGPT",
                "vocab_size": vocab_size,
                "d": d,
                "T": T,
                "L": L,
                "h": h,
                "dropout": dropout,
                "batch_size": batch_size,
                "max_steps": max_steps,
                "lr_inicial": lr,
                "eta_min": eta_min,
                "weight_decay": 0.02,
                "num_params": num_params,
                "seed": 42,
            })
            for s, tr, vl in zip(historico_steps, historico_train, historico_val):
                mlflow.log_metric("train_loss", tr, step=s)
                mlflow.log_metric("val_loss", vl, step=s)
                mlflow.log_metric("val_perplexidade", math.exp(vl), step=s)
            mlflow.log_metrics({
                "best_val_loss": round(melhor_val_loss, 4),
                "best_perplexidade": round(math.exp(melhor_val_loss), 2),
                "tempo_segundos": round(tempo_total, 1),
            })
            mlflow.log_artifact(os.path.join("graficos", "curva_loss.png"))
            mlflow.log_artifact(os.path.join("models", "metricas_treino.json"))
            mlflow.log_artifact(caminho_modelo)
    except ImportError:
        pass

    # 8. Teste de geracao ao final do treino
    checkpoint = torch.load(caminho_modelo, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    for prompt in ["Grande é o Senhor", "Porque Ele vive", "Vem, Santo Espírito", "Chuvas de graça"]:
        idx = torch.tensor([codificar(prompt, stoi)], dtype=torch.long, device=device)
        gerado = generate(
            model,
            idx,
            max_new_tokens=65,
            temperatura=0.5,
            top_k=6,
            top_p=0.85,
            bloquear_repeticao_ngram=3,
            bloquear_id=unk_id,
            penalidade_repeticao=1.15,
            ignorar_penalidade=ignorar_penalidade,
            newline_id=stoi.get("\n"),
            bonus_rima=2.5,
            mapa_rimas=mapa_rimas,
            itos=itos,
        )
        print(f"\nExemplo [{prompt}]:")
        print("-" * 55)
        print(decodificar(gerado[0].tolist(), itos, cortar_frase_final=True))
    print("=" * 55)


if __name__ == "__main__":
    main()
