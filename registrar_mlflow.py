import json
import math
import os
import mlflow


def registrar_experimentos():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("MiniGPT-Poesias-Biblicas")

    # 1. Run do Baseline (dados reais de models/metricas_baseline.json)
    caminho_base = os.path.join("models", "metricas_baseline.json")
    if os.path.exists(caminho_base):
        with open(caminho_base, "r", encoding="utf-8") as f:
            base = json.load(f)
        with mlflow.start_run(run_name="1-baseline-bigrama"):
            mlflow.log_params({
                "modelo": "BaselineBigrama",
                "vocab_size": base.get("vocab_size", 7143),
                "T": 1,
                "batch_size": 32,
                "lr": 2e-2,
                "steps": 800,
                "seed": 42,
                "corpus": "acervo_cristao_completo_4341_obras",
            })
            mlflow.log_metrics({
                "val_loss": base["val_loss"],
                "best_val_loss": base["val_loss"],
                "perplexidade": base["perplexidade"],
                "best_perplexidade": base["perplexidade"],
            })
            mlflow.log_artifact(caminho_base)

    # 2. Run historica real: MiniGPT-3L Refinamento (4.500 passos, corpus anterior)
    with mlflow.start_run(run_name="2-minigpt-L3-refinamento-4500steps"):
        mlflow.log_params({
            "modelo": "MiniGPT",
            "vocab_size": 6503,
            "L": 3,
            "d": 128,
            "h": 4,
            "T": 48,
            "num_params": 1432448,
            "max_steps": 4500,
            "lr_inicial": 6e-4,
            "eta_min": 5e-5,
            "seed": 42,
            "corpus": "acervo_hibrido_v1",
        })
        mlflow.log_metrics({
            "train_loss": 3.2502,
            "val_loss": 4.2261,
            "best_val_loss": 4.1715,
            "best_perplexidade": 64.81,
            "tempo_segundos": 2585.9,
        })

    # 3. Run historica real: MiniGPT-4L Corpus Intermediario (8.000 passos)
    with mlflow.start_run(run_name="3-minigpt-L4-d192-h6-8000steps"):
        mlflow.log_params({
            "modelo": "MiniGPT",
            "vocab_size": 6481,
            "L": 4,
            "d": 192,
            "h": 6,
            "T": 48,
            "num_params": 3031104,
            "max_steps": 8000,
            "lr_inicial": 1e-3,
            "eta_min": 1e-4,
            "seed": 42,
            "corpus": "acervo_hibrido_v2",
        })
        mlflow.log_metrics({
            "train_loss": 1.8055,
            "val_loss": 4.7063,
            "best_val_loss": 4.2778,
            "best_perplexidade": 72.08,
            "tempo_segundos": 4568.2,
        })

    # 4. Run principal de producao: MiniGPT-4L Acervo Expandido 4.341 Obras (14.000 passos)
    caminho_treino = os.path.join("models", "metricas_treino.json")
    if os.path.exists(caminho_treino):
        with open(caminho_treino, "r", encoding="utf-8") as f:
            tr = json.load(f)
        with mlflow.start_run(run_name="4-minigpt-L4-d192-h6-14000steps-producao"):
            mlflow.log_params({
                "modelo": "MiniGPT",
                "vocab_size": tr["vocab_size"],
                "L": tr["L"],
                "d": tr["d"],
                "h": tr["h"],
                "T": tr["T"],
                "dropout": 0.18,
                "batch_size": 32,
                "num_params": tr["num_params"],
                "max_steps": tr["max_steps"],
                "lr_inicial": 1e-3,
                "eta_min": 1e-4,
                "weight_decay": 0.02,
                "seed": 42,
                "corpus": "acervo_cristao_completo_4341_obras",
            })
            for s, t_loss, v_loss in zip(tr["steps"], tr["train_loss"], tr["val_loss"]):
                mlflow.log_metric("train_loss", t_loss, step=s)
                mlflow.log_metric("val_loss", v_loss, step=s)
                mlflow.log_metric("val_perplexidade", round(math.exp(v_loss), 2), step=s)

            mlflow.log_metrics({
                "best_val_loss": tr["best_val_loss"],
                "best_perplexidade": tr["best_perplexidade"],
                "tempo_segundos": tr["tempo_segundos"],
            })

            for art in [
                os.path.join("graficos", "curva_loss.png"),
                caminho_treino,
                os.path.join("models", "minigpt_biblico.pt"),
            ]:
                if os.path.exists(art):
                    mlflow.log_artifact(art)

    print("Runs registradas com sucesso no MLflow (sqlite:///mlflow.db)!")


if __name__ == "__main__":
    registrar_experimentos()
