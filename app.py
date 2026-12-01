"""
Sistema de Apoio à Decisão (SAD) — Avaliação de Gordura Corporal por Medidas de Fita Métrica
Base de Dados Oficial: Body Fat Prediction Dataset (Penrose et al. / Johnson — Kaggle)
Técnicas comparadas: Árvore de Decisão (max_depth=4) vs. Regressão Logística
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# =============================================================================
# Configuração da Página e Constantes
# =============================================================================
st.set_page_config(
    page_title="SAD — Avaliação de Gordura Corporal por Fita Métrica",
    page_icon="📏",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
DECISION_TREE_PATH = MODELS_DIR / "decision_tree.joblib"
LOGISTIC_REGRESSION_PATH = MODELS_DIR / "logistic_regression.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"

METHOD_DT = "Árvore de Decisão"
METHOD_LR = "Regressão Logística"

LABEL_SAUDAVEL = "Percentual Saudável"
LABEL_ELEVADA = "Gordura Elevada / Atenção"

FEATURE_ORDER = [
    "Age",
    "Weight_kg",
    "Height_cm",
    "Neck",
    "Abdomen",
    "Hip",
]

FEATURE_META = {
    "Age": {
        "label": "Idade (anos)",
        "short": "Idade",
        "unit": "anos",
        "type": "int",
        "min": 18,
        "max": 90,
        "default": 42,
        "step": 1,
        "help": "Idade do avaliado em anos completos.",
    },
    "Weight_kg": {
        "label": "Peso Corporal (kg)",
        "short": "Peso",
        "unit": "kg",
        "type": "float",
        "min": 40.0,
        "max": 150.0,
        "default": 80.0,
        "step": 0.5,
        "help": "Massa corporal medida em balança comum, em quilogramas (ex.: 78.5).",
    },
    "Height_cm": {
        "label": "Altura (cm)",
        "short": "Altura",
        "unit": "cm",
        "type": "float",
        "min": 140.0,
        "max": 220.0,
        "default": 178.0,
        "step": 0.5,
        "help": "Estatura em centímetros medida com fita métrica ou estadiômetro (ex.: 178.0).",
    },
    "Neck": {
        "label": "Circunferência do Pescoço (cm)",
        "short": "Pescoço",
        "unit": "cm",
        "type": "float",
        "min": 25.0,
        "max": 55.0,
        "default": 38.0,
        "step": 0.5,
        "help": "Medida com fita métrica logo abaixo da laringe, mantendo a fita horizontal.",
    },
    "Abdomen": {
        "label": "Circunferência do Abdômen / Cintura (cm)",
        "short": "Abdômen",
        "unit": "cm",
        "type": "float",
        "min": 60.0,
        "max": 155.0,
        "default": 92.0,
        "step": 0.5,
        "help": "Medida com fita métrica na linha do umbigo, com o abdômen relaxado (principal indicador de gordura visceral).",
    },
    "Hip": {
        "label": "Circunferência do Quadril (cm)",
        "short": "Quadril",
        "unit": "cm",
        "type": "float",
        "min": 75.0,
        "max": 155.0,
        "default": 99.0,
        "step": 0.5,
        "help": "Medida com fita métrica na região de maior projeção do quadril/glúteos.",
    },
}

# =============================================================================
# Estilos CSS Customizados
# =============================================================================
st.markdown(
    """
    <style>
    .result-card {
        padding: 1.35rem 1.5rem;
        border-radius: 12px;
        border-left: 6px solid;
        margin-bottom: 1rem;
    }
    .card-elevada {
        background-color: rgba(234, 88, 12, 0.10);
        border-left-color: #ea580c;
    }
    .card-saudavel {
        background-color: rgba(22, 163, 74, 0.10);
        border-left-color: #16a34a;
    }
    .rule-box {
        background-color: rgba(37, 99, 235, 0.07);
        border: 1px solid rgba(37, 99, 235, 0.25);
        border-left: 5px solid #2563eb;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        font-family: "Consolas", "Courier New", monospace;
        font-size: 0.94rem;
        line-height: 1.65;
        margin-bottom: 0.75rem;
    }
    .step-badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        background-color: rgba(37, 99, 235, 0.14);
        color: #1d4ed8;
        margin-right: 0.45rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# Carregamento de Artefatos e Estado da Sessão
# =============================================================================
@st.cache_resource
def load_artifacts():
    """Carrega os modelos treinados e metadados salvos em models/."""
    if not (
        DECISION_TREE_PATH.exists()
        and LOGISTIC_REGRESSION_PATH.exists()
        and METADATA_PATH.exists()
    ):
        return None, None, None

    dt_model = joblib.load(DECISION_TREE_PATH)
    lr_model = joblib.load(LOGISTIC_REGRESSION_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return dt_model, lr_model, metadata


SAVED_EXPERIMENTS_PATH = ROOT_DIR / "data" / "experimentos_gordura_corporal_sad.csv"


def load_saved_experiments() -> list[dict]:
    """Carrega os testes manuais previamente salvos em CSV (se o arquivo existir)."""
    if not SAVED_EXPERIMENTS_PATH.exists():
        return []
    try:
        df_saved = pd.read_csv(SAVED_EXPERIMENTS_PATH)
        return df_saved.to_dict(orient="records")
    except Exception:  # noqa: BLE001
        return []


def init_session_state() -> None:
    """Inicializa variáveis persistentes da sessão Streamlit."""
    if "experimentos_bf" not in st.session_state:
        st.session_state["experimentos_bf"] = load_saved_experiments()
    if "ultima_avaliacao_bf" not in st.session_state:
        st.session_state["ultima_avaliacao_bf"] = None
    if "contador_avaliacoes_bf" not in st.session_state:
        st.session_state["contador_avaliacoes_bf"] = 0


def estimate_us_navy_bf(height_cm: float, neck_cm: float, abdomen_cm: float) -> float | None:
    """
    Estimativa auxiliar do percentual de gordura pela fórmula clássica da Marinha dos EUA
    (US Navy Method — métrica):
      %BF = 495 / (1.0324 - 0.19077 * log10(Abdômen - Pescoço) + 0.15456 * log10(Altura)) - 450
    Exibida apenas como referência complementar ao SAD.
    """
    diff = abdomen_cm - neck_cm
    if diff <= 1.0 or height_cm <= 50.0:
        return None
    denom = 1.0324 - 0.19077 * math.log10(diff) + 0.15456 * math.log10(height_cm)
    if denom <= 0:
        return None
    bf = (495.0 / denom) - 450.0
    return round(max(min(bf, 60.0), 2.0), 1)


# =============================================================================
# Explicabilidade e Gráficos (Plotly)
# =============================================================================
def create_bodyfat_gauge(prob_elevada: float, predicted_class: int) -> go.Figure:
    """Gauge Chart (0% a 100%) com a probabilidade de gordura corporal elevada (≥ 20%)."""
    pct = prob_elevada * 100.0
    bar_color = "#ea580c" if predicted_class == 1 else "#16a34a"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 42}},
            title={
                "text": "Probabilidade de Gordura Corporal Elevada (≥ 20%)<br>"
                "<span style='font-size:0.8em;color:gray'>Limiar de decisão: 50,0%</span>",
                "font": {"size": 16},
            },
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748b"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "white",
                "borderwidth": 1,
                "bordercolor": "#cbd5e1",
                "steps": [
                    {"range": [0, 35], "color": "rgba(22, 163, 74, 0.20)"},
                    {"range": [35, 50], "color": "rgba(234, 179, 8, 0.22)"},
                    {"range": [50, 70], "color": "rgba(249, 115, 22, 0.25)"},
                    {"range": [70, 100], "color": "rgba(220, 38, 38, 0.25)"},
                ],
                "threshold": {
                    "line": {"color": "#1e293b", "width": 4},
                    "thickness": 0.80,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(
        height=315,
        margin=dict(l=20, r=20, t=65, b=15),
    )
    return fig


def extract_decision_tree_rules(dt_model, X_input: pd.DataFrame) -> dict:
    """Extrai o caminho exato de regras 'SE ... ENTÃO ...' em linguagem natural."""
    tree = dt_model.tree_
    values_array = X_input[FEATURE_ORDER].to_numpy(dtype=float)

    node_indicator = dt_model.decision_path(X_input[FEATURE_ORDER])
    leaf_id = int(dt_model.apply(X_input[FEATURE_ORDER])[0])
    node_indices = node_indicator.indices[
        node_indicator.indptr[0] : node_indicator.indptr[1]
    ]

    steps = []
    for depth, node_id in enumerate(node_indices, start=1):
        node_id = int(node_id)
        if node_id == leaf_id:
            continue

        feature_idx = int(tree.feature[node_id])
        feature_col = FEATURE_ORDER[feature_idx]
        info = FEATURE_META[feature_col]
        threshold = float(tree.threshold[node_id])
        val = float(values_array[0, feature_idx])

        went_left = val <= threshold
        branch_text = (
            "Condição atendida (ramo esquerdo)"
            if went_left
            else "Condição oposta (ramo direito)"
        )
        op = "≤" if went_left else ">"
        op_extenso = "for menor ou igual a" if went_left else "for maior que"

        val_fmt = f"{val:.0f}" if info["type"] == "int" else f"{val:.1f}"
        thr_fmt = f"{threshold:.1f}"
        unit_str = f" {info['unit']}" if info["unit"] else ""

        cond_natural = f"{info['short']} ({val_fmt}{unit_str}) {op} {thr_fmt}{unit_str}"
        detalhe_natural = (
            f"**SE** `{info['short']}` medido (**{val_fmt}{unit_str}**) "
            f"{op_extenso} **{thr_fmt}{unit_str}**"
        )

        steps.append(
            {
                "passo": depth,
                "node_id": node_id,
                "feature_col": feature_col,
                "condicao_natural": cond_natural,
                "detalhe_natural": detalhe_natural,
                "branch": branch_text,
            }
        )

    raw_counts = tree.value[leaf_id][0]
    total_samples = int(tree.n_node_samples[leaf_id])
    if np.isclose(raw_counts.sum(), 1.0):
        n_saud = int(round(float(raw_counts[0]) * total_samples))
        n_elev = int(round(float(raw_counts[1]) * total_samples))
        prob_elev = float(raw_counts[1])
    else:
        n_saud = int(round(float(raw_counts[0])))
        n_elev = int(round(float(raw_counts[1])))
        prob_elev = float(n_elev / max(n_saud + n_elev, 1))

    pred_label = LABEL_ELEVADA if prob_elev >= 0.5 else LABEL_SAUDAVEL

    return {
        "steps": steps,
        "leaf_id": leaf_id,
        "leaf_samples": total_samples,
        "leaf_saudavel": n_saud,
        "leaf_elevada": n_elev,
        "leaf_prob_elevada": prob_elev,
        "pred_label": pred_label,
    }


def create_decision_tree_diagram(dt_model, X_input: pd.DataFrame) -> go.Figure:
    """
    Gera um diagrama interativo em Plotly da Árvore de Decisão completa (max_depth=4),
    destacando em cor forte exatamente o caminho percorrido pelo avaliado atual.
    """
    tree = dt_model.tree_
    node_indicator = dt_model.decision_path(X_input[FEATURE_ORDER])
    active_path = [
        int(n)
        for n in node_indicator.indices[
            node_indicator.indptr[0] : node_indicator.indptr[1]
        ]
    ]
    active_set = set(active_path)
    active_leaf = active_path[-1]
    active_edges = {
        (active_path[i], active_path[i + 1]) for i in range(len(active_path) - 1)
    }

    # Posicionamento hierárquico sem sobreposição (folhas espaçadas uniformemente)
    positions: dict[int, tuple[float, float]] = {}
    leaf_counter = [0]

    def assign_positions(node_id: int, depth: int) -> float:
        left = int(tree.children_left[node_id])
        right = int(tree.children_right[node_id])
        if left == right:  # Nó folha
            x_pos = float(leaf_counter[0])
            leaf_counter[0] += 1
        else:
            x_left = assign_positions(left, depth + 1)
            x_right = assign_positions(right, depth + 1)
            x_pos = (x_left + x_right) / 2.0
        positions[node_id] = (x_pos, -float(depth))
        return x_pos

    assign_positions(0, 0)

    fig = go.Figure()

    # 1. Arestas inativas (cinza suave) e ativas (azul destaque)
    inactive_x, inactive_y = [], []
    active_x, active_y = [], []

    for node_id in positions:
        left = int(tree.children_left[node_id])
        right = int(tree.children_right[node_id])
        if left == right:
            continue
        x0, y0 = positions[node_id]
        for child_id, edge_label in [(left, "Sim (≤)"), (right, "Não (>)")]:
            x1, y1 = positions[child_id]
            is_active = (node_id, child_id) in active_edges
            if is_active:
                active_x.extend([x0, x1, None])
                active_y.extend([y0, y1, None])
                # Rótulo da decisão no meio da aresta ativa
                fig.add_annotation(
                    x=(x0 + x1) / 2.0,
                    y=(y0 + y1) / 2.0 + 0.08,
                    text=f"<b>{edge_label}</b>",
                    showarrow=False,
                    font=dict(size=10, color="#1d4ed8"),
                    bgcolor="rgba(255,255,255,0.92)",
                    borderpad=2,
                )
            else:
                inactive_x.extend([x0, x1, None])
                inactive_y.extend([y0, y1, None])

    fig.add_trace(
        go.Scatter(
            x=inactive_x,
            y=inactive_y,
            mode="lines",
            line=dict(color="#cbd5e1", width=1.6),
            hoverinfo="none",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=active_x,
            y=active_y,
            mode="lines",
            line=dict(color="#2563eb", width=4.0),
            hoverinfo="none",
            showlegend=False,
        )
    )

    # 2. Nós (caixas legíveis + pontos invisíveis para tooltip detalhado)
    hover_x, hover_y, hover_texts = [], [], []
    for node_id, (x, y) in positions.items():
        left = int(tree.children_left[node_id])
        right = int(tree.children_right[node_id])
        is_leaf = left == right
        is_active = node_id in active_set

        total_samples = int(tree.n_node_samples[node_id])
        raw_counts = tree.value[node_id][0]
        if np.isclose(raw_counts.sum(), 1.0):
            n_saud = int(round(float(raw_counts[0]) * total_samples))
            n_elev = int(round(float(raw_counts[1]) * total_samples))
            prob_elev = float(raw_counts[1])
        else:
            n_saud = int(round(float(raw_counts[0])))
            n_elev = int(round(float(raw_counts[1])))
            prob_elev = float(n_elev / max(n_saud + n_elev, 1))

        pred_is_elev = prob_elev >= 0.5
        pred_short = "Gord. Elevada" if pred_is_elev else "Saudável"

        if is_leaf:
            box_text = (
                f"<b>{'★ ' if node_id == active_leaf else ''}{pred_short}</b><br>"
                f"{prob_elev * 100:.0f}% (n={total_samples})"
            )
            hover_msg = (
                f"<b>Nó Folha #{node_id}</b>{' (Caminho do avaliado)' if is_active else ''}<br>"
                f"Classificação: <b>{LABEL_ELEVADA if pred_is_elev else LABEL_SAUDAVEL}</b><br>"
                f"Amostras no treino: {total_samples} ({n_saud} Saudáveis | {n_elev} Gord. Elevada)<br>"
                f"Prob. Gordura Elevada: {prob_elev * 100:.1f}%<br>"
                f"Impureza Gini: {tree.impurity[node_id]:.3f}"
            )
            if node_id == active_leaf:
                bg = "#ffedd5" if pred_is_elev else "#dcfce7"
                bd = "#ea580c" if pred_is_elev else "#16a34a"
                fg = "#9a3412" if pred_is_elev else "#166534"
                bw = 2.6
            else:
                bg = "#fff7ed" if pred_is_elev else "#f0fdf4"
                bd = "#cbd5e1"
                fg = "#64748b"
                bw = 1.0
        else:
            feat_col = FEATURE_ORDER[int(tree.feature[node_id])]
            info = FEATURE_META[feat_col]
            thr = float(tree.threshold[node_id])
            unit_str = f" {info['unit']}" if info["unit"] else ""
            box_text = f"<b>{info['short']}</b><br>≤ {thr:.1f}{unit_str}"
            hover_msg = (
                f"<b>Nó Interno #{node_id}</b>{' (Caminho do avaliado)' if is_active else ''}<br>"
                f"Regra: <b>{info['short']} ≤ {thr:.1f}{unit_str}</b><br>"
                f"Amostras: {total_samples} ({n_saud} Saudáveis | {n_elev} Gord. Elevada)<br>"
                f"Impureza Gini: {tree.impurity[node_id]:.3f}"
            )
            if is_active:
                bg = "#eff6ff"
                bd = "#2563eb"
                fg = "#1e3a8a"
                bw = 2.4
            else:
                bg = "#f8fafc"
                bd = "#cbd5e1"
                fg = "#64748b"
                bw = 1.0

        fig.add_annotation(
            x=x,
            y=y,
            text=box_text,
            showarrow=False,
            font=dict(size=9.5 if is_active else 8.5, color=fg),
            bgcolor=bg,
            bordercolor=bd,
            borderwidth=bw,
            borderpad=5,
            align="center",
        )
        hover_x.append(x)
        hover_y.append(y)
        hover_texts.append(hover_msg)

    fig.add_trace(
        go.Scatter(
            x=hover_x,
            y=hover_y,
            mode="markers",
            marker=dict(size=24, opacity=0),
            hovertext=hover_texts,
            hoverinfo="text",
            showlegend=False,
        )
    )

    xs = [p[0] for p in positions.values()]
    ys = [p[1] for p in positions.values()]
    fig.update_layout(
        title="Árvore de Decisão Completa (max_depth=4) — Caminho Percorrido em Destaque",
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[min(xs) - 0.8, max(xs) + 0.8],
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[min(ys) - 0.55, max(ys) + 0.55],
        ),
        height=490,
        margin=dict(l=10, r=10, t=50, b=10),
        plot_bgcolor="white",
    )
    return fig


def extract_logistic_contributions(lr_model, X_input: pd.DataFrame) -> dict:
    """
    Calcula a contribuição individual exata de cada medida corporal no espaço de log-odds:
        z = intercepto + soma(coef_i * x_padronizado_i)
    """
    scaler = lr_model.named_steps["scaler"]
    classifier = lr_model.named_steps["classifier"]

    X_ordered = X_input[FEATURE_ORDER]
    x_raw = X_ordered.to_numpy(dtype=float)[0]
    x_scaled = scaler.transform(X_ordered)[0]
    coefs = classifier.coef_[0]
    intercept = float(classifier.intercept_[0])

    contributions = coefs * x_scaled
    total_log_odds = float(intercept + np.sum(contributions))
    prob_elevada = float(1.0 / (1.0 + np.exp(-total_log_odds)))

    rows = []
    for idx, col in enumerate(FEATURE_ORDER):
        info = FEATURE_META[col]
        contrib = float(contributions[idx])
        if info["type"] == "int":
            val_display = f"{int(round(x_raw[idx]))} {info['unit']}"
        else:
            val_display = f"{x_raw[idx]:.1f} {info['unit']}"

        rows.append(
            {
                "Coluna": col,
                "Medida Corporal": info["short"],
                "Valor Medido": val_display,
                "Valor Padronizado (z)": round(float(x_scaled[idx]), 3),
                "Peso do Modelo (β)": round(float(coefs[idx]), 4),
                "Contribuição (Log-Odds)": round(contrib, 4),
                "Impacto": (
                    "Puxa para Gordura Elevada (+)"
                    if contrib >= 0
                    else "Puxa para Percentual Saudável (-)"
                ),
                "AbsContrib": abs(contrib),
            }
        )

    df_contrib = (
        pd.DataFrame(rows)
        .sort_values(by="AbsContrib", ascending=True)
        .reset_index(drop=True)
    )

    return {
        "df": df_contrib,
        "intercept": intercept,
        "sum_contributions": float(np.sum(contributions)),
        "total_log_odds": total_log_odds,
        "prob_elevada": prob_elevada,
    }


def create_logistic_contribution_chart(df_contrib: pd.DataFrame) -> go.Figure:
    """Gráfico de barras horizontais com o impacto de cada circunferência / medida."""
    colors = [
        "#ea580c" if val > 0 else "#16a34a"
        for val in df_contrib["Contribuição (Log-Odds)"]
    ]

    hover_text = [
        (
            f"<b>{row['Medida Corporal']}</b><br>"
            f"Valor medido: {row['Valor Medido']}<br>"
            f"Valor padronizado (z): {row['Valor Padronizado (z)']:+.2f}<br>"
            f"Peso (β): {row['Peso do Modelo (β)']:+.4f}<br>"
            f"<b>Contribuição (β × z): {row['Contribuição (Log-Odds)']:+.4f}</b><br>"
            f"{row['Impacto']}"
        )
        for _, row in df_contrib.iterrows()
    ]

    fig = go.Figure(
        go.Bar(
            x=df_contrib["Contribuição (Log-Odds)"],
            y=df_contrib["Medida Corporal"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in df_contrib["Contribuição (Log-Odds)"]],
            textposition="outside",
            hovertext=hover_text,
            hoverinfo="text",
        )
    )

    max_abs = max(float(df_contrib["AbsContrib"].max()), 0.5) * 1.32
    fig.add_vline(x=0, line_width=1.5, line_color="#475569")
    fig.update_layout(
        title="Contribuição de Cada Medida Corporal na Predição (Log-Odds)",
        xaxis_title="← Puxa para Percentual Saudável (Verde)   |   Puxa para Gordura Elevada (Laranja) →",
        yaxis_title="",
        xaxis=dict(range=[-max_abs, max_abs], zeroline=True),
        height=350,
        margin=dict(l=20, r=30, t=55, b=45),
        showlegend=False,
    )
    return fig


# =============================================================================
# Métricas e Gráficos dos Testes Manuais
# =============================================================================
def classify_outcome(pred_label: str, real_label: str) -> str:
    """
    Classe positiva (1) = Gordura Elevada / Atenção.
    Classe negativa (0) = Percentual Saudável.
    """
    if pred_label == LABEL_ELEVADA and real_label == LABEL_ELEVADA:
        return "VP"
    if pred_label == LABEL_ELEVADA and real_label == LABEL_SAUDAVEL:
        return "FP"
    if pred_label == LABEL_SAUDAVEL and real_label == LABEL_SAUDAVEL:
        return "VN"
    return "FN"


def compute_method_metrics(df_tests: pd.DataFrame, method_name: str) -> dict:
    """Calcula VP, FP, VN, FN, Precisão, Recall, F-Score e Acurácia para um método."""
    subset = df_tests[df_tests["Método"] == method_name]
    total = int(len(subset))
    vp = int((subset["Resultado"] == "VP").sum())
    fp = int((subset["Resultado"] == "FP").sum())
    vn = int((subset["Resultado"] == "VN").sum())
    fn = int((subset["Resultado"] == "FN").sum())

    precisao = vp / (vp + fp) if (vp + fp) > 0 else 0.0
    recall = vp / (vp + fn) if (vp + fn) > 0 else 0.0
    f_score = (
        2.0 * precisao * recall / (precisao + recall)
        if (precisao + recall) > 0
        else 0.0
    )
    acuracia = (vp + vn) / total if total > 0 else 0.0

    return {
        "total": total,
        "vp": vp,
        "fp": fp,
        "vn": vn,
        "fn": fn,
        "precisao": precisao,
        "recall": recall,
        "f_score": f_score,
        "acuracia": acuracia,
    }


def create_confusion_matrix_figure(metrics: dict, title: str) -> go.Figure:
    """Heatmap 2x2 da Matriz de Confusão (Positivo = Gordura Elevada / Atenção)."""
    z = [
        [metrics["vp"], metrics["fn"]],
        [metrics["fp"], metrics["vn"]],
    ]
    labels = [
        [f"VP<br>{metrics['vp']}", f"FN<br>{metrics['fn']}"],
        [f"FP<br>{metrics['fp']}", f"VN<br>{metrics['vn']}"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=[f"Previsto: {LABEL_ELEVADA}", f"Previsto: {LABEL_SAUDAVEL}"],
            y=[f"Real: {LABEL_ELEVADA}", f"Real: {LABEL_SAUDAVEL}"],
            text=labels,
            texttemplate="%{text}",
            textfont={"size": 15},
            colorscale="Blues",
            showscale=False,
            hovertemplate="%{y} | %{x}<br>Contagem: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        height=305,
        margin=dict(l=20, r=20, t=50, b=20),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def create_metrics_comparison_chart(dt_m: dict, lr_m: dict) -> go.Figure:
    """Gráfico comparativo de Precisão, Recall, F-Score e Acurácia entre os 2 métodos."""
    metric_names = ["Precisão", "Recall (Sensibilidade)", "F-Score (F1)", "Acurácia"]
    dt_vals = [
        dt_m["precisao"] * 100,
        dt_m["recall"] * 100,
        dt_m["f_score"] * 100,
        dt_m["acuracia"] * 100,
    ]
    lr_vals = [
        lr_m["precisao"] * 100,
        lr_m["recall"] * 100,
        lr_m["f_score"] * 100,
        lr_m["acuracia"] * 100,
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                name=METHOD_DT,
                x=metric_names,
                y=dt_vals,
                marker_color="#2563eb",
                text=[f"{v:.1f}%" for v in dt_vals],
                textposition="outside",
            ),
            go.Bar(
                name=METHOD_LR,
                x=metric_names,
                y=lr_vals,
                marker_color="#ea580c",
                text=[f"{v:.1f}%" for v in lr_vals],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(
        title="Comparativo de Desempenho nos Testes Manuais (%)",
        barmode="group",
        yaxis=dict(title="Percentual (%)", range=[0, 115]),
        height=360,
        margin=dict(l=20, r=20, t=55, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# =============================================================================
# Aplicação Principal
# =============================================================================
def main() -> None:
    init_session_state()
    dt_model, lr_model, metadata = load_artifacts()

    if dt_model is None or lr_model is None or metadata is None:
        st.error(
            "⚠️ Os modelos treinados não foram encontrados na pasta `models/`. "
            "Execute primeiro o pipeline de treinamento no terminal:\n\n"
            "`python src/train.py`"
        )
        st.stop()

    # -------------------------------------------------------------------------
    # Barra Lateral (Progresso e Guia de Medição com Fita Métrica)
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.title("📏 SAD — Gordura Corporal")
        st.caption(
            "Avaliação de composição corporal usando apenas **balança e fita métrica** "
            "(Body Fat Prediction Dataset — Kaggle)."
        )
        st.divider()

        st.subheader("Progresso dos Testes Manuais")
        experimentos = st.session_state["experimentos_bf"]
        n_total = len(experimentos)
        n_dt = sum(1 for r in experimentos if r["Método"] == METHOD_DT)
        n_lr = sum(1 for r in experimentos if r["Método"] == METHOD_LR)

        st.progress(min(n_total / 24.0, 1.0))
        col_s1, col_s2 = st.columns(2)
        col_s1.metric("Árvore", f"{n_dt}/12")
        col_s2.metric("Reg. Logística", f"{n_lr}/12")
        st.caption(f"Total registrado na sessão: **{n_total} / 24** testes.")

        st.divider()
        st.subheader("Como Testar (24 Testes)")
        st.markdown(
            """
            1. Consulte um registro em `data/casos_teste_manual.csv` (ou meça com fita métrica).
            2. Preencha as **6 medidas corporais** (kg e cm).
            3. Escolha **Árvore de Decisão** ou **Regressão Logística**.
            4. Clique em **Executar Avaliação Corporal**.
            5. Informe o **Gabarito Real** e clique em **Registrar Teste**.
            6. Repita com o outro método e confira a aba **Registro de Experimentos**.
            """
        )

        st.divider()
        st.info(
            "**Faixa de Corte (ACSM/ACE):**\n"
            "- **< 20%:** Percentual Saudável\n"
            "- **≥ 20%:** Gordura Elevada / Atenção"
        )

    # -------------------------------------------------------------------------
    # Cabeçalho Principal
    # -------------------------------------------------------------------------
    st.title("📏 Sistema de Apoio à Decisão — Avaliação de Gordura Corporal por Medidas Corporais")
    st.markdown(
        "Triagem de composição corporal apenas com **balança e fita métrica** (6 medidas simples), "
        "classificando entre **Percentual Saudável** (`< 20%`) e **Gordura Elevada / Atenção** (`≥ 20%`), "
        "comparando **Árvore de Decisão** (`max_depth=4`) e **Regressão Logística** (`StandardScaler + LogisticRegression`)."
    )

    tab_avaliacao, tab_experimentos, tab_sobre = st.tabs(
        [
            "📏 Avaliação Corporal",
            "📊 Registro de Experimentos (Testes Manuais)",
            "ℹ️ Sobre o Sistema e Base de Dados",
        ]
    )

    # =========================================================================
    # ABA 1 — AVALIAÇÃO CORPORAL (6 MEDIDAS DE FITA MÉTRICA + GAUGE + EXPLICABILIDADE)
    # =========================================================================
    with tab_avaliacao:
        st.subheader("Inserção Manual das Medidas Corporais (Balança + Fita Métrica)")
        st.caption(
            "Informe as 6 medidas simples em **kg** e **cm**, selecione o método de classificação "
            "e clique em **Executar Avaliação Corporal**."
        )

        with st.form("form_gordura_corporal"):
            col_cfg1, col_cfg2 = st.columns([1.8, 1.0])
            with col_cfg1:
                metodo_selecionado = st.radio(
                    "Método de Classificação",
                    options=[METHOD_DT, METHOD_LR],
                    horizontal=True,
                    help="Selecione explicitamente qual técnica realizará a classificação.",
                )
            with col_cfg2:
                caso_id_input = st.text_input(
                    "Identificação do Avaliado / Caso (opcional)",
                    placeholder="Ex.: Caso 01",
                    help="Rótulo opcional para identificar o caso na tabela de experimentos.",
                )

            st.markdown("---")
            col_c1, col_c2 = st.columns(2)

            with col_c1:
                st.markdown("##### 👤 Dados Básicos (Balança e Estatura)")
                age = st.number_input(
                    FEATURE_META["Age"]["label"],
                    min_value=FEATURE_META["Age"]["min"],
                    max_value=FEATURE_META["Age"]["max"],
                    value=FEATURE_META["Age"]["default"],
                    step=FEATURE_META["Age"]["step"],
                    help=FEATURE_META["Age"]["help"],
                )
                weight_kg = st.number_input(
                    FEATURE_META["Weight_kg"]["label"],
                    min_value=FEATURE_META["Weight_kg"]["min"],
                    max_value=FEATURE_META["Weight_kg"]["max"],
                    value=FEATURE_META["Weight_kg"]["default"],
                    step=FEATURE_META["Weight_kg"]["step"],
                    format="%.1f",
                    help=FEATURE_META["Weight_kg"]["help"],
                )
                height_cm = st.number_input(
                    FEATURE_META["Height_cm"]["label"],
                    min_value=FEATURE_META["Height_cm"]["min"],
                    max_value=FEATURE_META["Height_cm"]["max"],
                    value=FEATURE_META["Height_cm"]["default"],
                    step=FEATURE_META["Height_cm"]["step"],
                    format="%.1f",
                    help=FEATURE_META["Height_cm"]["help"],
                )

            with col_c2:
                st.markdown("##### 📏 Circunferências (Fita Métrica)")
                neck = st.number_input(
                    FEATURE_META["Neck"]["label"],
                    min_value=FEATURE_META["Neck"]["min"],
                    max_value=FEATURE_META["Neck"]["max"],
                    value=FEATURE_META["Neck"]["default"],
                    step=FEATURE_META["Neck"]["step"],
                    format="%.1f",
                    help=FEATURE_META["Neck"]["help"],
                )
                abdomen = st.number_input(
                    FEATURE_META["Abdomen"]["label"],
                    min_value=FEATURE_META["Abdomen"]["min"],
                    max_value=FEATURE_META["Abdomen"]["max"],
                    value=FEATURE_META["Abdomen"]["default"],
                    step=FEATURE_META["Abdomen"]["step"],
                    format="%.1f",
                    help=FEATURE_META["Abdomen"]["help"],
                )
                hip = st.number_input(
                    FEATURE_META["Hip"]["label"],
                    min_value=FEATURE_META["Hip"]["min"],
                    max_value=FEATURE_META["Hip"]["max"],
                    value=FEATURE_META["Hip"]["default"],
                    step=FEATURE_META["Hip"]["step"],
                    format="%.1f",
                    help=FEATURE_META["Hip"]["help"],
                )

            submitted = st.form_submit_button(
                "Executar Avaliação Corporal",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            inputs_model = {
                "Age": int(age),
                "Weight_kg": float(weight_kg),
                "Height_cm": float(height_cm),
                "Neck": float(neck),
                "Abdomen": float(abdomen),
                "Hip": float(hip),
            }

            X_input = pd.DataFrame([inputs_model], columns=FEATURE_ORDER)
            model = dt_model if metodo_selecionado == METHOD_DT else lr_model

            proba = model.predict_proba(X_input)[0]
            prob_saudavel = float(proba[0])
            prob_elevada = float(proba[1])
            pred_int = int(model.predict(X_input)[0])
            pred_label = LABEL_ELEVADA if pred_int == 1 else LABEL_SAUDAVEL

            if metodo_selecionado == METHOD_DT:
                explanation = extract_decision_tree_rules(dt_model, X_input)
            else:
                explanation = extract_logistic_contributions(lr_model, X_input)

            imc_aux = float(weight_kg) / ((float(height_cm) / 100.0) ** 2)
            rcq_aux = float(abdomen) / float(hip)
            navy_bf_aux = estimate_us_navy_bf(float(height_cm), float(neck), float(abdomen))

            st.session_state["contador_avaliacoes_bf"] += 1
            st.session_state["ultima_avaliacao_bf"] = {
                "eval_id": st.session_state["contador_avaliacoes_bf"],
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "caso_id": caso_id_input.strip(),
                "metodo": metodo_selecionado,
                "inputs": inputs_model,
                "imc_aux": round(imc_aux, 1),
                "rcq_aux": round(rcq_aux, 2),
                "navy_bf_aux": navy_bf_aux,
                "pred_int": pred_int,
                "pred_label": pred_label,
                "prob_elevada": prob_elevada,
                "prob_saudavel": prob_saudavel,
                "explanation": explanation,
                "saved": False,
            }

        # Exibe resultado da última avaliação
        res = st.session_state.get("ultima_avaliacao_bf")
        if res is not None:
            st.divider()
            st.subheader("Resultado da Avaliação de Composição Corporal")

            col_card, col_gauge = st.columns([1.08, 1.12])
            with col_card:
                is_elev = res["pred_int"] == 1
                card_cls = "card-elevada" if is_elev else "card-saudavel"
                titulo_card = (
                    "⚠️ GORDURA ELEVADA / ATENÇÃO (≥ 20%)"
                    if is_elev
                    else "✅ PERCENTUAL SAUDÁVEL (< 20%)"
                )
                orientacao = (
                    "As medidas corporais indicam <strong>percentual de gordura acima da faixa ideal (≥ 20%)</strong>. "
                    "Recomenda-se protocolo voltado à recomposição corporal (déficit calórico moderado, "
                    "treino resistido + aeróbio progressivo e reavaliação periódica de circunferências)."
                    if is_elev
                    else "As medidas corporais indicam <strong>composição corporal dentro da faixa saudável (< 20%)</strong>. "
                    "Indicado manter rotina de treinamento padrão, hipertrofia ou condicionamento geral "
                    "com acompanhamento periódico."
                )

                st.markdown(
                    f"""
                    <div class="result-card {card_cls}">
                        <h3 style="margin-top:0; margin-bottom:0.45rem;">{titulo_card}</h3>
                        <p style="margin-bottom:0.4rem;"><strong>Método selecionado:</strong> {res['metodo']}</p>
                        <p style="margin-bottom:0;">{orientacao}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                m1, m2, m3 = st.columns(3)
                navy_txt = f"{res['navy_bf_aux']:.1f}%" if res["navy_bf_aux"] is not None else "—"
                m1.metric("% Gordura (Fórmula US Navy)*", navy_txt)
                m2.metric("IMC (informativo)", f"{res['imc_aux']:.1f} kg/m²")
                m3.metric("Relação Cintura/Quadril", f"{res['rcq_aux']:.2f}")
                st.caption(
                    "*Estimativa complementar pela fórmula da Marinha dos EUA (Altura, Pescoço e Abdômen); "
                    "a classificação oficial acima é feita pelo modelo de Machine Learning selecionado."
                )

                with st.expander("Ver as 6 medidas utilizadas nesta avaliação"):
                    resumo_df = pd.DataFrame(
                        [
                            {
                                "Medida": FEATURE_META[c]["label"],
                                "Valor": res["inputs"][c],
                            }
                            for c in FEATURE_ORDER
                        ]
                    )
                    st.dataframe(resumo_df, use_container_width=True, hide_index=True)

            with col_gauge:
                fig_gauge = create_bodyfat_gauge(res["prob_elevada"], res["pred_int"])
                st.plotly_chart(fig_gauge, use_container_width=True)

            # -----------------------------------------------------------------
            # Explicabilidade em Tempo Real
            # -----------------------------------------------------------------
            st.divider()
            st.subheader(f"Explicabilidade em Tempo Real — {res['metodo']}")

            if res["metodo"] == METHOD_DT:
                exp = res["explanation"]
                steps = exp["steps"]

                if steps:
                    condicoes_juntas = " E ".join(
                        f"({s['condicao_natural']})" for s in steps
                    )
                    regra_completa = (
                        f"SE {condicoes_juntas}<br>"
                        f"ENTÃO Classificação = <strong>{exp['pred_label']}</strong> "
                        f"(Probabilidade de Gordura Elevada: {exp['leaf_prob_elevada'] * 100:.1f}%)"
                    )
                else:
                    regra_completa = (
                        f"ENTÃO Classificação = <strong>{exp['pred_label']}</strong> "
                        f"(Nó raiz folha — Probabilidade: {exp['leaf_prob_elevada'] * 100:.1f}%)"
                    )

                st.markdown("##### Caminho Exato de Regras (SE ... ENTÃO ...)")
                st.markdown(
                    f'<div class="rule-box">{regra_completa}</div>',
                    unsafe_allow_html=True,
                )

                st.markdown("##### Passo a Passo na Árvore de Decisão (Raiz → Folha)")
                for s in steps:
                    st.markdown(
                        f"<span class='step-badge'>Passo {s['passo']} (Nó #{s['node_id']})</span> "
                        f"{s['detalhe_natural']} → _{s['branch']}_",
                        unsafe_allow_html=True,
                    )

                st.success(
                    f"**Nó Folha #{exp['leaf_id']} atingido:** reúne **{exp['leaf_samples']}** "
                    f"indivíduos do conjunto de treinamento (**{exp['leaf_saudavel']} Saudáveis** e "
                    f"**{exp['leaf_elevada']} Gordura Elevada** → probabilidade empírica = "
                    f"**{exp['leaf_prob_elevada'] * 100:.1f}%**)."
                )

                with st.expander("🌳 Ver Árvore de Decisão Visual (caminho do avaliado destacado)"):
                    X_tree_view = pd.DataFrame([res["inputs"]], columns=FEATURE_ORDER)
                    fig_tree = create_decision_tree_diagram(dt_model, X_tree_view)
                    st.plotly_chart(fig_tree, use_container_width=True)
                    st.caption(
                        "Dica: passe o mouse sobre qualquer nó da árvore para inspecionar "
                        "a regra completa, contagem de amostras e índice Gini. "
                        "As bordas e linhas em destaque mostram exatamente o caminho percorrido "
                        "por este avaliado até o nó folha final (★)."
                    )
            else:
                exp = res["explanation"]
                df_contrib = exp["df"]

                fig_contrib = create_logistic_contribution_chart(df_contrib)
                st.plotly_chart(fig_contrib, use_container_width=True)

                c_l1, c_l2, c_l3, c_l4 = st.columns(4)
                c_l1.metric("Intercepto (β₀)", f"{exp['intercept']:+.3f}")
                c_l2.metric("Soma das Contribuições", f"{exp['sum_contributions']:+.3f}")
                c_l3.metric("Log-Odds Total (z)", f"{exp['total_log_odds']:+.3f}")
                c_l4.metric("Prob. Elevada σ(z)", f"{exp['prob_elevada'] * 100:.1f}%")

                st.caption(
                    "Na Regressão Logística padronizada (`StandardScaler`), cada medida contribui "
                    "aditivamente para o log-odds (`βᵢ × zᵢ`). Barras **laranjas (+)** puxam o perfil "
                    "para **Gordura Elevada**; barras **verdes (-)** puxam para **Percentual Saudável**."
                )

                with st.expander("Tabela detalhada das contribuições por medida (z-score e β)"):
                    st.dataframe(
                        df_contrib.sort_values(by="AbsContrib", ascending=False)[
                            [
                                "Medida Corporal",
                                "Valor Medido",
                                "Valor Padronizado (z)",
                                "Peso do Modelo (β)",
                                "Contribuição (Log-Odds)",
                                "Impacto",
                            ]
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )

            # -----------------------------------------------------------------
            # Registro do Experimento Manual (st.session_state)
            # -----------------------------------------------------------------
            st.divider()
            st.subheader("Registrar Resultado nos Experimentos Manuais")
            st.caption(
                "Informe o gabarito real deste caso (consultado externamente em "
                "`data/casos_teste_manual.csv`) e clique em **Registrar Teste**."
            )

            col_g1, col_g2, col_g3 = st.columns([1.15, 1.65, 1.0])
            default_label = (
                res["caso_id"]
                if res["caso_id"]
                else f"Caso #{len(st.session_state['experimentos_bf']) + 1:02d}"
            )
            with col_g1:
                caso_salvar = st.text_input(
                    "Identificação na Tabela",
                    value=default_label,
                    key=f"caso_label_{res['eval_id']}",
                )
            with col_g2:
                gabarito_real = st.radio(
                    "Gabarito Real do Caso",
                    options=[LABEL_SAUDAVEL, LABEL_ELEVADA],
                    horizontal=True,
                    key=f"gabarito_real_{res['eval_id']}",
                )
            with col_g3:
                st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
                registrar_btn = st.button(
                    "Registrar Teste",
                    type="primary",
                    use_container_width=True,
                    key=f"btn_registrar_{res['eval_id']}",
                )

            if registrar_btn:
                outcome_tag = classify_outcome(res["pred_label"], gabarito_real)
                registro = {
                    "ID": len(st.session_state["experimentos_bf"]) + 1,
                    "Horário": res["timestamp"],
                    "Caso": caso_salvar.strip() or default_label,
                    "Método": res["metodo"],
                    "Predição": res["pred_label"],
                    "Prob. Gordura Elevada (%)": round(res["prob_elevada"] * 100.0, 2),
                    "Gabarito Real": gabarito_real,
                    "Resultado": outcome_tag,
                    "Idade": res["inputs"]["Age"],
                    "Peso (kg)": res["inputs"]["Weight_kg"],
                    "Altura (cm)": res["inputs"]["Height_cm"],
                    "Pescoço (cm)": res["inputs"]["Neck"],
                    "Abdômen (cm)": res["inputs"]["Abdomen"],
                    "Quadril (cm)": res["inputs"]["Hip"],
                }
                st.session_state["experimentos_bf"].append(registro)
                st.session_state["ultima_avaliacao_bf"]["saved"] = True

                desc_map = {
                    "VP": "Verdadeiro Positivo (identificou corretamente Gordura Elevada)",
                    "FP": "Falso Positivo (sinalizou Gordura Elevada em perfil saudável)",
                    "VN": "Verdadeiro Negativo (identificou corretamente Percentual Saudável)",
                    "FN": "Falso Negativo (classificou como saudável alguém com Gordura Elevada)",
                }
                st.success(
                    f"✅ Teste registrado! **{registro['Caso']}** ({registro['Método']}) → "
                    f"Predito: **{registro['Predição']}** | Real: **{gabarito_real}** → "
                    f"**{outcome_tag}**: {desc_map[outcome_tag]}."
                )
            elif res.get("saved"):
                st.info(
                    "Esta avaliação já foi registrada. Troque o método ou insira o próximo "
                    "caso para continuar os 24 testes manuais."
                )

    # =========================================================================
    # ABA 2 — REGISTRO DE EXPERIMENTOS (TESTES MANUAIS)
    # =========================================================================
    with tab_experimentos:
        st.subheader("Registro de Experimentos (Testes Manuais)")
        st.caption(
            "Classe Positiva (1): **Gordura Elevada / Atenção** (`BodyFat ≥ 20%`) | "
            "Classe Negativa (0): **Percentual Saudável** (`BodyFat < 20%`)."
        )

        lista_exp = st.session_state["experimentos_bf"]
        if not lista_exp:
            st.info(
                "Nenhum experimento manual foi registrado nesta sessão.\n\n"
                "Vá até a aba **📏 Avaliação Corporal**, preencha as 6 medidas corporais de um caso "
                "(consultando `data/casos_teste_manual.csv`), execute a avaliação para cada "
                "método e clique em **Registrar Teste**."
            )
            if SAVED_EXPERIMENTS_PATH.exists():
                if st.button("📂 Recarregar Testes Manuais Salvos (CSV)", type="secondary"):
                    st.session_state["experimentos_bf"] = load_saved_experiments()
                    st.rerun()
        else:
            df_exp = pd.DataFrame(lista_exp)
            dt_m = compute_method_metrics(df_exp, METHOD_DT)
            lr_m = compute_method_metrics(df_exp, METHOD_LR)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total de Testes Registrados", len(df_exp))
            k2.metric("Árvore de Decisão", f"{dt_m['total']} testes")
            k3.metric("Regressão Logística", f"{lr_m['total']} testes")
            k4.metric("Progresso da Meta (24)", f"{min(len(df_exp) / 24 * 100, 100):.0f}%")

            st.divider()
            st.markdown("#### Comparativo de Métricas — Árvore de Decisão vs. Regressão Logística")

            comp_df = pd.DataFrame(
                [
                    {
                        "Método": METHOD_DT,
                        "Testes": dt_m["total"],
                        "VP": dt_m["vp"],
                        "FP": dt_m["fp"],
                        "VN": dt_m["vn"],
                        "FN": dt_m["fn"],
                        "Precisão": f"{dt_m['precisao']:.4f} ({dt_m['precisao'] * 100:.1f}%)",
                        "Recall": f"{dt_m['recall']:.4f} ({dt_m['recall'] * 100:.1f}%)",
                        "F-Score": f"{dt_m['f_score']:.4f} ({dt_m['f_score'] * 100:.1f}%)",
                        "Acurácia": f"{dt_m['acuracia']:.4f} ({dt_m['acuracia'] * 100:.1f}%)",
                    },
                    {
                        "Método": METHOD_LR,
                        "Testes": lr_m["total"],
                        "VP": lr_m["vp"],
                        "FP": lr_m["fp"],
                        "VN": lr_m["vn"],
                        "FN": lr_m["fn"],
                        "Precisão": f"{lr_m['precisao']:.4f} ({lr_m['precisao'] * 100:.1f}%)",
                        "Recall": f"{lr_m['recall']:.4f} ({lr_m['recall'] * 100:.1f}%)",
                        "F-Score": f"{lr_m['f_score']:.4f} ({lr_m['f_score'] * 100:.1f}%)",
                        "Acurácia": f"{lr_m['acuracia']:.4f} ({lr_m['acuracia'] * 100:.1f}%)",
                    },
                ]
            )
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            st.markdown("#### Matrizes de Confusão Lado a Lado (VP, FP, VN, FN)")
            col_cm1, col_cm2 = st.columns(2)

            with col_cm1:
                st.plotly_chart(
                    create_confusion_matrix_figure(
                        dt_m, f"Matriz de Confusão — {METHOD_DT}"
                    ),
                    use_container_width=True,
                )
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("VP", dt_m["vp"])
                c2.metric("FP", dt_m["fp"])
                c3.metric("VN", dt_m["vn"])
                c4.metric("FN", dt_m["fn"])

            with col_cm2:
                st.plotly_chart(
                    create_confusion_matrix_figure(
                        lr_m, f"Matriz de Confusão — {METHOD_LR}"
                    ),
                    use_container_width=True,
                )
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("VP", lr_m["vp"])
                c2.metric("FP", lr_m["fp"])
                c3.metric("VN", lr_m["vn"])
                c4.metric("FN", lr_m["fn"])

            st.plotly_chart(
                create_metrics_comparison_chart(dt_m, lr_m),
                use_container_width=True,
            )

            if dt_m["total"] > 0 and lr_m["total"] > 0:
                if lr_m["recall"] > dt_m["recall"]:
                    melhor_recall = METHOD_LR
                elif dt_m["recall"] > lr_m["recall"]:
                    melhor_recall = METHOD_DT
                else:
                    melhor_recall = "Empate entre os dois métodos"

                st.info(
                    f"**Análise em Avaliação Física:** Reduzir **Falsos Negativos (FN)** — "
                    f"elevando o **Recall** — ajuda a não deixar sem orientação nutricional/física "
                    f"pessoas com gordura corporal elevada (incluindo gordura visceral). "
                    f"Até agora: **{METHOD_DT}** teve **{dt_m['fn']} FN** "
                    f"(Recall = **{dt_m['recall'] * 100:.1f}%**) e **{METHOD_LR}** teve **{lr_m['fn']} FN** "
                    f"(Recall = **{lr_m['recall'] * 100:.1f}%**). Maior sensibilidade atual: **{melhor_recall}**."
                )

            st.divider()
            st.markdown("#### Histórico Completo dos Testes Registrados")
            st.dataframe(df_exp, use_container_width=True, hide_index=True)

            col_b1, col_b2, col_b3 = st.columns([1.4, 1.0, 1.0])
            csv_bytes = df_exp.to_csv(index=False).encode("utf-8-sig")

            with col_b1:
                st.download_button(
                    label="⬇️ Exportar Tabela Final em CSV",
                    data=csv_bytes,
                    file_name="experimentos_gordura_corporal_sad.csv",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True,
                )
            with col_b2:
                if st.button("↩️ Remover Último Registro", use_container_width=True):
                    st.session_state["experimentos_bf"].pop()
                    st.rerun()
            with col_b3:
                if st.button("🗑️ Limpar Todos os Testes", use_container_width=True):
                    st.session_state["experimentos_bf"] = []
                    st.rerun()

    # =========================================================================
    # ABA 3 — SOBRE O SISTEMA E BASE DE DADOS
    # =========================================================================
    with tab_sobre:
        st.subheader("Sobre o Sistema de Apoio à Decisão (SAD)")
        clean = metadata["cleaning_report"]
        st.markdown(
            f"""
            ### 1. Objetivo do Sistema
            Este Sistema de Apoio à Decisão estima se uma pessoa está com **Percentual de Gordura
            Corporal Saudável (< 20%)** ou **Gordura Corporal Elevada / Atenção (≥ 20%)** usando
            apenas **6 medidas simples** coletadas com **balança comum e fita métrica** (Idade,
            Peso em kg, Altura em cm, Pescoço, Abdômen e Quadril em cm) — sem precisar de adipômetro,
            bioimpedância ou pesagem hidrostática.

            ### 2. Base de Dados Oficial
            - **Nome:** {metadata['dataset_name']}
            - **Link oficial no Kaggle:** [{metadata['dataset_url']}]({metadata['dataset_url']})
            - **Origem científica:** Penrose et al. (1985) / Roger W. Johnson (*Journal of Statistics Education*),
              com percentual real de gordura medido por **pesagem hidrostática** (padrão-ouro laboratorial).
            - **Registros originais:** {clean['raw_rows']} | **Registros após limpeza:** {clean['clean_rows']}
              *(outliers extremos removidos: {clean['outliers_removed']}; unidades convertidas de libras/polegadas para kg/cm)*
            - **Distribuição do alvo binário (corte em {metadata['bodyfat_threshold']:.0f}%):**
              {metadata['class_distribution']['percentual_saudavel_0']} Saudáveis (0) e
              {metadata['class_distribution']['gordura_elevada_1']} Gordura Elevada (1).
            - **Split estratificado:** 80% treino ({metadata['train_samples']}) /
              20% teste ({metadata['test_samples']}), `random_state={metadata['random_state']}`.

            ### 3. Modelos Comparados
            - **Árvore de Decisão (`DecisionTreeClassifier`, `max_depth=4`):** gera regras
              diretas `"SE Abdômen > ... ENTÃO ..."` fáceis de interpretar na avaliação física.
            - **Regressão Logística (`Pipeline(StandardScaler + LogisticRegression)`):** pondera
              de forma linear e contínua todas as circunferências e dados antropométricos.
            """
        )

        st.markdown("#### Métricas de Referência no Conjunto de Teste Completo (20%)")
        st.caption(
            "Valores obtidos na validação automática durante o treinamento (`src/train.py`). "
            "Para os resultados dos testes manuais pela interface, consulte a aba "
            "**📊 Registro de Experimentos (Testes Manuais)**."
        )
        ref_rows = []
        for m_name, vals in metadata["test_metrics"].items():
            ref_rows.append(
                {
                    "Modelo": m_name,
                    "VP": vals["vp"],
                    "FP": vals["fp"],
                    "VN": vals["vn"],
                    "FN": vals["fn"],
                    "Precisão": f"{vals['precision'] * 100:.1f}%",
                    "Recall": f"{vals['recall'] * 100:.1f}%",
                    "F-Score": f"{vals['f1_score'] * 100:.1f}%",
                    "Acurácia": f"{vals['accuracy'] * 100:.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(ref_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
