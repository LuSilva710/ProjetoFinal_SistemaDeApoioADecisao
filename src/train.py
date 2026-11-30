"""
Script de treinamento do Sistema de Apoio à Decisão (SAD)
Tema: Avaliação de Percentual de Gordura Corporal por Medidas Corporais (Fita Métrica)
Base de Dados Oficial: Body Fat Prediction Dataset (Penrose et al. / Johnson — Kaggle)
Link oficial: https://www.kaggle.com/datasets/fedesoriano/body-fat-prediction-dataset

Etapas:
1. Carrega data/bodyfat.csv (ou baixa automaticamente de espelho público se ausente).
2. Converte unidades imperiais da base original para o padrão métrico brasileiro:
   - Weight (lbs) -> Weight_kg (kg)
   - Height (pol) -> Height_cm (cm)
3. Remove outliers extremos / erros conhecidos de digitação da base original
   (ex.: BodyFat <= 2% ou Height < 140 cm).
4. Seleciona 6 medidas corporais fáceis de coletar com balança e fita métrica
   (sem vazamento de dados — a coluna Density é descartada):
   - Age       (Idade em anos)
   - Weight_kg (Peso em kg)
   - Height_cm (Altura em cm)
   - Neck      (Circunferência do Pescoço em cm)
   - Abdomen   (Circunferência do Abdômen / Cintura em cm)
   - Hip       (Circunferência do Quadril em cm)
5. Cria o alvo binário (target) a partir do percentual real de gordura (BodyFat):
   - BodyFat <  20% -> 0 (Percentual Saudável)
   - BodyFat >= 20% -> 1 (Gordura Corporal Elevada / Atenção)
6. Executa split estratificado 80% treino / 20% teste e treina:
   - Árvore de Decisão (DecisionTreeClassifier, max_depth=4)
   - Regressão Logística (Pipeline com StandardScaler + LogisticRegression)
7. Salva os artefatos em models/ e exporta 12 casos reais balanceados (6 classe 0 e
   6 classe 1) do conjunto de teste para data/casos_teste_manual.csv.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Diretórios e caminhos
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

DATASET_PATH = DATA_DIR / "bodyfat.csv"
MANUAL_CASES_PATH = DATA_DIR / "casos_teste_manual.csv"

DECISION_TREE_PATH = MODELS_DIR / "decision_tree.joblib"
LOGISTIC_REGRESSION_PATH = MODELS_DIR / "logistic_regression.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"

KAGGLE_URL = "https://www.kaggle.com/datasets/fedesoriano/body-fat-prediction-dataset"
DATASET_SOURCES = [
    "https://raw.githubusercontent.com/Wilmo95/regression-body-fat/main/bodyfat.csv",
    "https://raw.githubusercontent.com/orons98/body-fat-prediction-ml-models/main/bodyfat.csv",
]

# 6 medidas fáceis com balança comum e fita métrica (em kg e cm)
FEATURE_COLUMNS = [
    "Age",
    "Weight_kg",
    "Height_cm",
    "Neck",
    "Abdomen",
    "Hip",
]

RAW_TARGET_COLUMN = "BodyFat"
BINARY_TARGET_COLUMN = "target"
BODYFAT_THRESHOLD = 20.0

CLASS_LABELS = {
    0: "Percentual Saudável",
    1: "Gordura Elevada / Atenção",
}

LBS_TO_KG = 0.45359237
INCHES_TO_CM = 2.54
RANDOM_STATE = 42


def download_or_load_dataset(csv_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Carrega data/bodyfat.csv ou baixa automaticamente de espelho público."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if csv_path.exists():
        print(f"[INFO] Carregando base local: {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        print("[INFO] Base local não encontrada. Tentando baixar bodyfat.csv...")
        df = None
        last_error: Exception | None = None
        for url in DATASET_SOURCES:
            try:
                print(f"[INFO] Baixando de: {url}")
                resp = requests.get(
                    url, headers={"User-Agent": "Mozilla/5.0"}, timeout=25
                )
                resp.raise_for_status()
                csv_path.write_text(resp.text, encoding="utf-8")
                df = pd.read_csv(csv_path)
                print(f"[OK] Base salva em: {csv_path}")
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                print(f"[AVISO] Falha ao baixar de {url}: {exc}")

        if df is None:
            raise RuntimeError(
                "Não foi possível baixar bodyfat.csv automaticamente. "
                f"Baixe manualmente do Kaggle ({KAGGLE_URL}) e salve em {csv_path}. "
                f"Último erro: {last_error}"
            )

    required = ["BodyFat", "Age", "Weight", "Height", "Neck", "Abdomen", "Hip"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Colunas ausentes em {csv_path}: {missing}")

    return df.copy()


def clean_and_convert(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Converte Weight (lbs -> kg) e Height (in -> cm), trata valores ausentes,
    remove duplicatas e outliers extremos biologicamente inválidos da base
    (ex.: BodyFat <= 2%, Height < 140 cm ou Weight > 150 kg) e cria o alvo binário.
    """
    df_work = df.copy()
    raw_rows = int(len(df_work))

    numeric_raw = ["BodyFat", "Age", "Weight", "Height", "Neck", "Abdomen", "Hip"]
    for col in numeric_raw:
        df_work[col] = pd.to_numeric(df_work[col], errors="coerce")

    missing_counts = {col: int(df_work[col].isna().sum()) for col in numeric_raw}
    total_missing = int(sum(missing_counts.values()))
    for col in numeric_raw:
        if df_work[col].isna().any():
            df_work[col] = df_work[col].fillna(float(df_work[col].median()))

    # Conversão para o sistema métrico brasileiro (kg e cm)
    df_work["Weight_kg"] = (df_work["Weight"] * LBS_TO_KG).round(1)
    df_work["Height_cm"] = (df_work["Height"] * INCHES_TO_CM).round(1)

    before_dedup = len(df_work)
    df_work = df_work.drop_duplicates().reset_index(drop=True)
    duplicates_removed = int(before_dedup - len(df_work))

    # Remoção dos outliers conhecidos (erro de altura 29.5 pol, BodyFat 0%, peso extremo >150kg)
    out_bf = (df_work["BodyFat"] <= 2.0) | (df_work["BodyFat"] > 55.0)
    out_h = (df_work["Height_cm"] < 140.0) | (df_work["Height_cm"] > 220.0)
    out_w = (df_work["Weight_kg"] < 40.0) | (df_work["Weight_kg"] > 150.0)
    valid_mask = ~(out_bf | out_h | out_w)

    df_clean = df_work.loc[valid_mask].copy().reset_index(drop=True)
    outliers_removed = int(len(df_work) - len(df_clean))

    # Alvo binário: BodyFat >= 20% -> 1 (Gordura Elevada / Atenção)
    df_clean[BINARY_TARGET_COLUMN] = (
        df_clean[RAW_TARGET_COLUMN] >= BODYFAT_THRESHOLD
    ).astype(int)

    cleaning_report = {
        "raw_rows": raw_rows,
        "clean_rows": int(len(df_clean)),
        "duplicates_removed": duplicates_removed,
        "missing_values_imputed": total_missing,
        "outliers_removed": outliers_removed,
        "outlier_breakdown": {
            "bodyfat_invalido": int(out_bf.sum()),
            "altura_invalida": int(out_h.sum()),
            "peso_extremo": int(out_w.sum()),
        },
    }
    return df_clean, cleaning_report


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Calcula métricas completas de classificação no conjunto de teste."""
    y_pred = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "vp": int(tp),
        "fp": int(fp),
        "vn": int(tn),
        "fn": int(fn),
    }


def export_manual_test_cases(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    bf_test: pd.Series,
    output_path: Path = MANUAL_CASES_PATH,
    n_per_class: int = 6,
) -> pd.DataFrame:
    """
    Exporta 12 registros reais e balanceados (6 Percentual Saudável e
    6 Gordura Elevada / Atenção) do conjunto de teste em kg e cm.
    """
    test_df = X_test.copy()
    test_df["BodyFat_real_%"] = bf_test.values
    test_df[BINARY_TARGET_COLUMN] = y_test.values

    classe_0 = test_df[test_df[BINARY_TARGET_COLUMN] == 0].sample(
        n=n_per_class, random_state=RANDOM_STATE
    )
    classe_1 = test_df[test_df[BINARY_TARGET_COLUMN] == 1].sample(
        n=n_per_class, random_state=RANDOM_STATE
    )

    casos = pd.concat([classe_0, classe_1], axis=0).sample(
        frac=1.0, random_state=RANDOM_STATE
    )
    casos = casos.reset_index(drop=True)

    casos["Age"] = casos["Age"].round(0).astype(int)
    casos["Weight_kg"] = casos["Weight_kg"].round(1)
    casos["Height_cm"] = casos["Height_cm"].round(1)
    casos["Neck"] = casos["Neck"].round(1)
    casos["Abdomen"] = casos["Abdomen"].round(1)
    casos["Hip"] = casos["Hip"].round(1)
    casos["BodyFat_real_%"] = casos["BodyFat_real_%"].round(1)

    casos.insert(0, "Caso_ID", [f"Caso {i:02d}" for i in range(1, len(casos) + 1)])
    casos["Gabarito"] = casos[BINARY_TARGET_COLUMN].map(CLASS_LABELS)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    casos.to_csv(output_path, index=False)
    return casos


def train_and_save() -> None:
    """Executa o pipeline completo de treinamento, avaliação e exportação."""
    df_raw = download_or_load_dataset()
    print(f"[INFO] Registros brutos carregados: {len(df_raw)}")

    df_clean, cleaning_report = clean_and_convert(df_raw)
    print(
        f"[INFO] Após limpeza e conversão (kg/cm): {cleaning_report['clean_rows']} registros "
        f"(outliers removidos: {cleaning_report['outliers_removed']})"
    )

    X = df_clean[FEATURE_COLUMNS]
    y = df_clean[BINARY_TARGET_COLUMN]
    bf_series = df_clean[RAW_TARGET_COLUMN]

    X_train, X_test, y_train, y_test, _, bf_test = train_test_split(
        X,
        y,
        bf_series,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print(
        f"[INFO] Split estratificado 80/20 — Treino: {len(X_train)} | Teste: {len(X_test)}"
    )
    print(
        f"[INFO] Distribuição do alvo (BodyFat >= {BODYFAT_THRESHOLD}%) — "
        f"Classe 0 (Percentual Saudável): {(y == 0).sum()} | "
        f"Classe 1 (Gordura Elevada / Atenção): {(y == 1).sum()}"
    )

    # Modelo 1: Árvore de Decisão (max_depth=4 para regras claras e legíveis)
    dt_model = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)
    dt_model.fit(X_train, y_train)

    # Modelo 2: Regressão Logística (Pipeline com StandardScaler + LogisticRegression)
    lr_model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
        ]
    )
    lr_model.fit(X_train, y_train)

    dt_metrics = evaluate_model(dt_model, X_test, y_test)
    lr_metrics = evaluate_model(lr_model, X_test, y_test)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(dt_model, DECISION_TREE_PATH)
    joblib.dump(lr_model, LOGISTIC_REGRESSION_PATH)

    feature_stats = {}
    for col in FEATURE_COLUMNS:
        feature_stats[col] = {
            "min": round(float(X_train[col].min()), 1),
            "max": round(float(X_train[col].max()), 1),
            "mean": round(float(X_train[col].mean()), 1),
            "median": round(float(X_train[col].median()), 1),
        }

    metadata = {
        "dataset_name": "Body Fat Prediction Dataset (Penrose et al. / Johnson — Kaggle)",
        "dataset_url": KAGGLE_URL,
        "cleaning_report": cleaning_report,
        "bodyfat_threshold": BODYFAT_THRESHOLD,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "class_distribution": {
            "percentual_saudavel_0": int((y == 0).sum()),
            "gordura_elevada_1": int((y == 1).sum()),
        },
        "feature_columns": FEATURE_COLUMNS,
        "class_labels": {"0": CLASS_LABELS[0], "1": CLASS_LABELS[1]},
        "feature_stats": feature_stats,
        "random_state": RANDOM_STATE,
        "test_metrics": {
            "Árvore de Decisão": dt_metrics,
            "Regressão Logística": lr_metrics,
        },
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    casos_df = export_manual_test_cases(X_test, y_test, bf_test)

    print("\n" + "=" * 72)
    print(f"RESULTADOS NO CONJUNTO DE TESTE COMPLETO (20% — {len(X_test)} registros)")
    print("=" * 72)
    for model_name, metrics in metadata["test_metrics"].items():
        print(
            f"{model_name:22s} | Acurácia: {metrics['accuracy']:.4f} | "
            f"Precisão: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f} | "
            f"F1: {metrics['f1_score']:.4f} | "
            f"VP={metrics['vp']} FP={metrics['fp']} VN={metrics['vn']} FN={metrics['fn']}"
        )

    print("\n[OK] Artefatos salvos em models/:")
    print(f"  - {DECISION_TREE_PATH}")
    print(f"  - {LOGISTIC_REGRESSION_PATH}")
    print(f"  - {METADATA_PATH}")
    print(f"[OK] 12 casos reais balanceados exportados para: {MANUAL_CASES_PATH}")
    print(
        f"     (Percentual Saudável [0]: {(casos_df[BINARY_TARGET_COLUMN] == 0).sum()} | "
        f"Gordura Elevada / Atenção [1]: {(casos_df[BINARY_TARGET_COLUMN] == 1).sum()})"
    )


if __name__ == "__main__":
    train_and_save()
