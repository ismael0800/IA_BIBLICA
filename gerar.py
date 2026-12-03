import os
import torch
from modelo import MiniGPT, generate
from tokenizador import codificar, decodificar


def carregar_modelo(caminho="models/minigpt_biblico.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    return model, stoi, itos, device


def main():
    caminho = os.path.join("models", "minigpt_biblico.pt")
    if not os.path.exists(caminho):
        print("Modelo ainda nao treinado. Execute primeiro: python treinar.py")
        return

    model, stoi, itos, device = carregar_modelo(caminho)
    unk_id = stoi["<unk>"]
    stopwords_comuns = {",", ".", ";", ":", "\n", "e", "de", "a", "o", "que", "do", "da", "em", "os", "as", "no", "na", "por", "com"}
    ignorar_penalidade = [stoi[w] for w in stopwords_comuns if w in stoi]
    print("MiniGPT de Musicas e Poesias Cristas (Acervo Hibrido) carregado!")
    print("Digite um inicio de verso (ou 'sair' para encerrar).\n")

    while True:
        prompt = input("Prompt > ").strip()
        if prompt.lower() == "sair":
            break
        if not prompt:
            prompt = "Grande é o Senhor"

        ids = codificar(prompt, stoi)
        if not ids:
            ids = [stoi.get("O", 1)]

        idx = torch.tensor([ids], dtype=torch.long, device=device)
        out = generate(
            model,
            idx,
            max_new_tokens=65,
            temperatura=0.5,
            top_k=8,
            bloquear_id=unk_id,
            penalidade_repeticao=1.15,
            ignorar_penalidade=ignorar_penalidade,
        )
        texto = decodificar(out[0].tolist(), itos, cortar_frase_final=True)

        print("\n--- Texto Gerado ---")
        print(texto)
        print("--------------------\n")


if __name__ == "__main__":
    main()
