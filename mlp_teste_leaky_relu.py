# -*- coding: utf-8 -*-
"""
Projeto Aplicado 3 - CiÃªncia de Dados
Experimentos MLP-A e MLP-B para classificaÃ§Ã£o de cenas aÃ©reas NWPU-RESISC45.

Estrutura esperada:
dataset/
    airport/
    beach/
    circular_farmland/
    dense_residential/
    desert/
    forest/
    harbor/
    mountain/
    river/
    storage_tank/

Uso:
    python mlp_experimentos.py
    python mlp_experimentos.py --dataset dataset --epochs 50 --batch-size 32

Este script:
- cria (e reutiliza) uma divisÃ£o treino/validaÃ§Ã£o/teste;
- detecta duplicatas exatas por SHA-256 e mantÃ©m arquivos duplicados no mesmo split;
- treina MLP-A e MLP-B com imagens RGB 128x128 achatadas;
- escolhe o melhor checkpoint pela macro-F1 da validaÃ§Ã£o;
- avalia os modelos no teste e salva mÃ©tricas, grÃ¡ficos, matrizes e erros.
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ---------------------------------------------------------------------
# ConfiguraÃ§Ãµes
# ---------------------------------------------------------------------

SEMENTE = 42
CLASSES = [
    "airport",
    "beach",
    "circular_farmland",
    "dense_residential",
    "desert",
    "forest",
    "harbor",
    "mountain",
    "river",
    "storage_tank",
]

TAMANHO_IMAGEM = (128, 128)
NUM_CLASSES = len(CLASSES)
AUTOTUNE = tf.data.AUTOTUNE

random.seed(SEMENTE)
np.random.seed(SEMENTE)
tf.random.set_seed(SEMENTE)


# ---------------------------------------------------------------------
# Descoberta e identificaÃ§Ã£o dos arquivos
# ---------------------------------------------------------------------

def hash_arquivo(caminho):
    """Hash SHA-256 do arquivo para detectar duplicatas exatas."""
    h = hashlib.sha256()
    with open(caminho, "rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(1024 * 1024), b""):
            h.update(bloco)
    return h.hexdigest()


def localizar_imagens(dataset_dir):
    registros = []
    extensoes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for classe_id, classe in enumerate(CLASSES):
        pasta = dataset_dir / classe
        if not pasta.exists():
            raise FileNotFoundError(f"NÃ£o encontrei a pasta da classe: {pasta}")

        arquivos = sorted(
            p for p in pasta.rglob("*")
            if p.is_file() and p.suffix.lower() in extensoes
        )

        if not arquivos:
            raise ValueError(f"Nenhuma imagem encontrada em {pasta}")

        for caminho in arquivos:
            registros.append({
                "caminho": str(caminho.resolve()),
                "classe": classe,
                "classe_id": classe_id,
                "grupo_hash": hash_arquivo(caminho),
            })

    df = pd.DataFrame(registros)
    print(f"Total de imagens encontradas: {len(df)}")
    print("Imagens por classe:")
    print(df["classe"].value_counts().reindex(CLASSES))
    print(f"Duplicatas exatas (arquivos alÃ©m dos grupos Ãºnicos): "
          f"{len(df) - df['grupo_hash'].nunique()}")
    return df


# ---------------------------------------------------------------------
# DivisÃ£o fixa em treino, validaÃ§Ã£o e teste
# ---------------------------------------------------------------------

def criar_splits(df, arquivo_splits, refazer=False):
    """
    Divide aproximadamente 70/15/15 usando StratifiedGroupKFold.
    A mesma imagem/hash nÃ£o aparece em splits diferentes.

    Com 20 folds, 3 folds (~15%) ficam para teste, 3 folds (~15%)
    para validaÃ§Ã£o e os demais (~70%) para treino.
    """
    if arquivo_splits.exists() and not refazer:
        splits = pd.read_csv(arquivo_splits)
        caminhos_atual = set(df["caminho"])
        caminhos_salvos = set(splits["caminho"])
        if caminhos_atual == caminhos_salvos:
            print(f"Reutilizando divisÃ£o salva: {arquivo_splits}")
            return splits
        print("Dataset mudou; uma nova divisÃ£o serÃ¡ criada.")

    splitter = StratifiedGroupKFold(
        n_splits=20,
        shuffle=True,
        random_state=SEMENTE,
    )

    fold_id = np.full(len(df), -1, dtype=int)
    X_dummy = np.zeros((len(df), 1))

    for fold, (_, indices_fold) in enumerate(
        splitter.split(X_dummy, df["classe_id"], groups=df["grupo_hash"])
    ):
        fold_id[indices_fold] = fold

    # 3 folds para teste, 3 para validaÃ§Ã£o, 14 para treino.
    df_splits = df.copy()
    df_splits["fold"] = fold_id
    df_splits["split"] = np.where(
        df_splits["fold"].isin([0, 1, 2]), "teste",
        np.where(df_splits["fold"].isin([3, 4, 5]), "validacao", "treino")
    )

    # Auditoria de vazamento por hash.
    contagem_splits_hash = df_splits.groupby("grupo_hash")["split"].nunique()
    if (contagem_splits_hash > 1).any():
        raise RuntimeError("Vazamento detectado: hash duplicado em splits diferentes.")

    arquivo_splits.parent.mkdir(parents=True, exist_ok=True)
    df_splits.to_csv(arquivo_splits, index=False)

    print("\nDistribuiÃ§Ã£o por split:")
    print(pd.crosstab(df_splits["split"], df_splits["classe"]))
    print(f"DivisÃ£o salva em: {arquivo_splits}")
    return df_splits


# ---------------------------------------------------------------------
# Pipeline tf.data
# ---------------------------------------------------------------------

def carregar_imagem(caminho, classe_id, augmentar=False):
    imagem_bytes = tf.io.read_file(caminho)

    imagem = tf.image.decode_image(
        imagem_bytes,
        channels=3,
        expand_animations=False
    )

    imagem.set_shape([None, None, 3])

    imagem = tf.image.resize(imagem, TAMANHO_IMAGEM)
    imagem = tf.cast(imagem, tf.float32) / 255.0

    if augmentar:
        # Aumento de dados somente no treinamento.
        imagem = tf.image.random_flip_left_right(imagem)
        imagem = tf.image.random_flip_up_down(imagem)

        k = tf.random.uniform(
            shape=[],
            minval=0,
            maxval=4,
            dtype=tf.int32
        )

        imagem = tf.image.rot90(imagem, k=k)

    # Entrada MLP: 128 x 128 x 3 = 49.152 atributos.
    imagem = tf.reshape(imagem, [128 * 128 * 3])

    return imagem, classe_id


def criar_dataset(df_split, treino, batch_size):
    caminhos = df_split["caminho"].values
    labels = df_split["classe_id"].values.astype(np.int32)

    ds = tf.data.Dataset.from_tensor_slices((caminhos, labels))
    if treino:
        ds = ds.shuffle(
            buffer_size=len(df_split),
            seed=SEMENTE,
            reshuffle_each_iteration=True,
        )

    ds = ds.map(
        lambda caminho, label: carregar_imagem(caminho, label, augmentar=treino),
        num_parallel_calls=AUTOTUNE,
    )
    ds = ds.batch(batch_size)
    ds = ds.prefetch(AUTOTUNE)
    return ds


# ---------------------------------------------------------------------
# Callback de macro-F1 na validaÃ§Ã£o
# ---------------------------------------------------------------------

class MacroF1Validacao(tf.keras.callbacks.Callback):
    def __init__(self, dataset_validacao):
        super().__init__()
        self.dataset_validacao = dataset_validacao

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        y_true = []
        y_pred = []

        for imagens, labels in self.dataset_validacao:
            probabilidades = self.model.predict(imagens, verbose=0)
            y_true.extend(labels.numpy().tolist())
            y_pred.extend(np.argmax(probabilidades, axis=1).tolist())

        valor_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        logs["val_f1_macro"] = valor_f1
        print(f" â€” val_f1_macro: {valor_f1:.4f}")


# ---------------------------------------------------------------------
# Arquiteturas MLP
# ---------------------------------------------------------------------

def construir_mlp_a():
    modelo = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(49152,)),
        tf.keras.layers.Dense(512, activation="relu"),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="MLP_A")
    return modelo



def construir_mlp_b():
    modelo = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(49152,)),

        tf.keras.layers.Dense(256),
        tf.keras.layers.LeakyReLU(negative_slope=0.01),
        tf.keras.layers.Dropout(0.25),

        tf.keras.layers.Dense(128),
        tf.keras.layers.LeakyReLU(negative_slope=0.01),
        tf.keras.layers.Dropout(0.25),

        tf.keras.layers.Dense(64),
        tf.keras.layers.LeakyReLU(negative_slope=0.01),
        tf.keras.layers.Dropout(0.20),

        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="MLP_B")
    return modelo



# ---------------------------------------------------------------------
# Treinamento
# ---------------------------------------------------------------------

def treinar_modelo(nome, construtor, treino_ds, validacao_ds, pasta_resultados,
                   epochs, batch_size):
    pasta_modelo = pasta_resultados / nome
    pasta_modelo.mkdir(parents=True, exist_ok=True)

    caminho_checkpoint = pasta_modelo / "melhor_modelo.keras"
    caminho_csv = pasta_modelo / "historico.csv"

    modelo = construtor()
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    modelo.summary()

    callback_f1 = MacroF1Validacao(validacao_ds)
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(caminho_checkpoint),
        monitor="val_f1_macro",
        mode="max",
        save_best_only=True,
        verbose=1,
    )
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_f1_macro",
        mode="max",
        patience=8,
        restore_best_weights=True,
        verbose=1,
    )
    csv_logger = tf.keras.callbacks.CSVLogger(str(caminho_csv))

    inicio = time.time()
    historico = modelo.fit(
        treino_ds,
        validation_data=validacao_ds,
        epochs=epochs,
        callbacks=[callback_f1, checkpoint, csv_logger],
        verbose=1,
    )
    tempo_treino = time.time() - inicio

    # Carrega explicitamente o melhor checkpoint segundo macro-F1 de validaÃ§Ã£o.
    melhor_modelo = tf.keras.models.load_model(caminho_checkpoint)
    melhor_modelo.save(pasta_modelo / "modelo_final.keras")

    hist_df = pd.DataFrame(historico.history)
    hist_df.to_csv(pasta_modelo / "historico_completo.csv", index=False)

    # Curvas de perda e acurÃ¡cia.
    if "loss" in hist_df:
        plt.figure(figsize=(8, 5))
        plt.plot(hist_df["loss"], label="Treino")
        if "val_loss" in hist_df:
            plt.plot(hist_df["val_loss"], label="ValidaÃ§Ã£o")
        plt.xlabel("Ã‰poca")
        plt.ylabel("Loss")
        plt.title(f"{nome} â€” Curva de perda")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(pasta_modelo / "curva_loss.png", dpi=150)
        plt.close()

    if "accuracy" in hist_df:
        plt.figure(figsize=(8, 5))
        plt.plot(hist_df["accuracy"], label="Treino")
        if "val_accuracy" in hist_df:
            plt.plot(hist_df["val_accuracy"], label="ValidaÃ§Ã£o")
        plt.xlabel("Ã‰poca")
        plt.ylabel("AcurÃ¡cia")
        plt.title(f"{nome} â€” Curva de acurÃ¡cia")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(pasta_modelo / "curva_acuracia.png", dpi=150)
        plt.close()

    if "val_f1_macro" in hist_df:
        plt.figure(figsize=(8, 5))
        plt.plot(hist_df["val_f1_macro"], label="F1 macro validaÃ§Ã£o")
        plt.xlabel("Ã‰poca")
        plt.ylabel("F1 macro")
        plt.title(f"{nome} â€” F1 macro na validaÃ§Ã£o")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(pasta_modelo / "curva_f1_macro.png", dpi=150)
        plt.close()

    tamanho_mb = caminho_checkpoint.stat().st_size / (1024 ** 2)
    resultado_treino = {
        "modelo": nome,
        "tempo_treino_segundos": tempo_treino,
        "epocas_treinadas": len(hist_df),
        "tamanho_checkpoint_mb": tamanho_mb,
        "parametros": int(melhor_modelo.count_params()),
    }
    return melhor_modelo, resultado_treino


# ---------------------------------------------------------------------
# AvaliaÃ§Ã£o no teste e artefatos
# ---------------------------------------------------------------------

def avaliar_modelo(nome, modelo, teste_ds, df_teste, pasta_resultados):
    pasta_modelo = pasta_resultados / nome
    y_true = []
    probabilidades = []

    for imagens, labels in teste_ds:
        probs = modelo.predict(imagens, verbose=0)
        y_true.extend(labels.numpy().tolist())
        probabilidades.extend(probs.tolist())

    y_true = np.asarray(y_true)
    probabilidades = np.asarray(probabilidades)
    y_pred = np.argmax(probabilidades, axis=1)

    acuracia = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    relatorio = classification_report(
        y_true,
        y_pred,
        labels=np.arange(NUM_CLASSES),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(relatorio).transpose().to_csv(
        pasta_modelo / "metricas_por_classe.csv"
    )

    matriz = confusion_matrix(y_true, y_pred, labels=np.arange(NUM_CLASSES))
    pd.DataFrame(matriz, index=CLASSES, columns=CLASSES).to_csv(
        pasta_modelo / "matriz_confusao_contagens.csv"
    )

    # Matriz normalizada por classe verdadeira (linhas).
    matriz_norm = matriz.astype(float) / np.maximum(matriz.sum(axis=1, keepdims=True), 1)
    pd.DataFrame(matriz_norm, index=CLASSES, columns=CLASSES).to_csv(
        pasta_modelo / "matriz_confusao_normalizada.csv"
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matriz, interpolation="nearest")
    ax.set_title(f"{nome} â€” Matriz de confusÃ£o (contagens)")
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe real")
    ax.set_xticks(np.arange(NUM_CLASSES), labels=CLASSES, rotation=45, ha="right")
    ax.set_yticks(np.arange(NUM_CLASSES), labels=CLASSES)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(pasta_modelo / "matriz_confusao.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matriz_norm, vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(f"{nome} â€” Matriz de confusÃ£o normalizada")
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe real")
    ax.set_xticks(np.arange(NUM_CLASSES), labels=CLASSES, rotation=45, ha="right")
    ax.set_yticks(np.arange(NUM_CLASSES), labels=CLASSES)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(pasta_modelo / "matriz_confusao_normalizada.png", dpi=160)
    plt.close(fig)

    # Arquivo de previsÃµes e atÃ© seis erros mais confiantes.
    df_pred = df_teste.reset_index(drop=True).copy()
    df_pred["classe_real_id"] = y_true
    df_pred["classe_prevista_id"] = y_pred
    df_pred["classe_prevista"] = [CLASSES[i] for i in y_pred]
    df_pred["confianca"] = probabilidades.max(axis=1)
    df_pred["correto"] = y_true == y_pred
    df_pred.to_csv(pasta_modelo / "predicoes_teste.csv", index=False)

    erros = df_pred[df_pred["correto"] == False].sort_values(
        "confianca", ascending=False
    ).head(6)
    erros.to_csv(pasta_modelo / "seis_erros_mais_confiantes.csv", index=False)

    # RelatÃ³rio textual completo.
    texto_relatorio = classification_report(
        y_true, y_pred, labels=np.arange(NUM_CLASSES),
        target_names=CLASSES, zero_division=0
    )
    (pasta_modelo / "relatorio_classificacao.txt").write_text(
        texto_relatorio, encoding="utf-8"
    )

    resumo = {
        "modelo": nome,
        "acuracia_teste": float(acuracia),
        "f1_macro_teste": float(f1_macro),
    }
    print(f"\n{nome} â€” Teste")
    print(f"AcurÃ¡cia: {acuracia:.4f}")
    print(f"F1 macro: {f1_macro:.4f}")
    print(texto_relatorio)
    return resumo


# ---------------------------------------------------------------------
# ExecuÃ§Ã£o
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Experimentos MLP para cenas aÃ©reas.")
    parser.add_argument("--dataset", type=str, default="dataset")
    parser.add_argument("--resultados", type=str, default="resultados_mlp")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--refazer-splits", action="store_true")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    pasta_resultados = Path(args.resultados)
    pasta_resultados.mkdir(parents=True, exist_ok=True)

    print("TensorFlow:", tf.__version__)
    print("Dispositivos:", tf.config.list_physical_devices())
    print("Dataset:", dataset_dir.resolve())

    df = localizar_imagens(dataset_dir)
    df_splits = criar_splits(
        df,
        pasta_resultados / "splits" / "divisao_dataset.csv",
        refazer=args.refazer_splits,
    )

    df_treino = df_splits[df_splits["split"] == "treino"].copy()
    df_validacao = df_splits[df_splits["split"] == "validacao"].copy()
    df_teste = df_splits[df_splits["split"] == "teste"].copy()

    treino_ds = criar_dataset(df_treino, True, args.batch_size)
    validacao_ds = criar_dataset(df_validacao, False, args.batch_size)
    teste_ds = criar_dataset(df_teste, False, args.batch_size)

    experimentos = [
    # ("MLP-A", construir_mlp_a),
    ("MLP-B", construir_mlp_b),
    ]   

    resultados_treino = []
    resultados_teste = []

    for nome, construtor in experimentos:
        print("\n" + "=" * 70)
        print("Treinando", nome)
        print("=" * 70)

        modelo, resumo_treino = treinar_modelo(
            nome, construtor, treino_ds, validacao_ds,
            pasta_resultados, args.epochs, args.batch_size,
        )
        resultados_treino.append(resumo_treino)

        resumo_teste = avaliar_modelo(
            nome, modelo, teste_ds, df_teste, pasta_resultados
        )
        resultados_teste.append(resumo_teste)

    df_resumo = pd.DataFrame(resultados_treino).merge(
        pd.DataFrame(resultados_teste), on="modelo"
    )
    df_resumo.to_csv(pasta_resultados / "comparacao_mlp.csv", index=False)
    print("\nResumo comparativo:")
    print(df_resumo.to_string(index=False))


if __name__ == "__main__":
    main()

