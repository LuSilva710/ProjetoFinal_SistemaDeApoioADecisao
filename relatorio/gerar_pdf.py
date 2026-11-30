"""
Gerador nativo do Relatório PDF — Projeto Final de Sistemas de Apoio à Decisão 2026
Tema: Avaliação de Percentual de Gordura Corporal por Medidas Corporais (Fita Métrica)

Como personalizar antes de entregar:
1. Edite ALUNOS e LINK_REPOSITORIO abaixo (se desejar).
2. Salve os prints da interface em relatorio/prints/ com os nomes:
   print1.png, print2.png, print3.png, print4.png
3. Execute: .\\.venv\\Scripts\\python.exe relatorio/gerar_pdf.py
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# =============================================================================
# Configurações Editáveis pelo Aluno
# =============================================================================
ALUNOS = "Ludmila Silva"
LINK_REPOSITORIO = "https://github.com/LuSilva710/ProjetoFinal_SistemaDeApoioADecisao"
DATA_RELATORIO = "30/11/2026"

# Caminhos do projeto
ROOT_DIR = Path(__file__).resolve().parent.parent
RELATORIO_DIR = ROOT_DIR / "relatorio"
PRINTS_DIR = RELATORIO_DIR / "prints"
CSV_EXPERIMENTOS = ROOT_DIR / "data" / "experimentos_gordura_corporal_sad.csv"
OUTPUT_PDF = RELATORIO_DIR / "Relatorio_ProjetoFinal_SAD.pdf"

KAGGLE_URL = "https://www.kaggle.com/datasets/fedesoriano/body-fat-prediction-dataset"

# Paleta de cores
NAVY = colors.HexColor("#1E3A8A")
BLUE = colors.HexColor("#2563EB")
ORANGE = colors.HexColor("#EA580C")
SLATE_900 = colors.HexColor("#0F172A")
SLATE_700 = colors.HexColor("#334155")
SLATE_500 = colors.HexColor("#64748B")
SLATE_200 = colors.HexColor("#E2E8F0")
SLATE_100 = colors.HexColor("#F1F5F9")
SLATE_50 = colors.HexColor("#F8FAFC")
BLUE_LIGHT = colors.HexColor("#EFF6FF")
BLUE_BORDER = colors.HexColor("#BFDBFE")
GREEN_BG = colors.HexColor("#F0FDF4")
GREEN_BORDER = colors.HexColor("#BBF7D0")
GREEN_DARK = colors.HexColor("#166534")
RED_BG = colors.HexColor("#FEE2E2")
RED_DARK = colors.HexColor("#991B1B")
AMBER_BG = colors.HexColor("#FEF3C7")
AMBER_DARK = colors.HexColor("#92400E")


def compute_metrics(df: pd.DataFrame, method: str) -> dict:
    sub = df[df["Método"] == method]
    n = len(sub)
    vp = int((sub["Resultado"] == "VP").sum())
    fp = int((sub["Resultado"] == "FP").sum())
    vn = int((sub["Resultado"] == "VN").sum())
    fn = int((sub["Resultado"] == "FN").sum())
    prec = vp / (vp + fp) if (vp + fp) > 0 else 0.0
    rec = vp / (vp + fn) if (vp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    acc = (vp + vn) / n if n > 0 else 0.0
    return {
        "n": n,
        "vp": vp,
        "fp": fp,
        "vn": vn,
        "fn": fn,
        "prec": prec,
        "rec": rec,
        "f1": f1,
        "acc": acc,
    }


def make_comparison_chart(dt_m: dict, lr_m: dict) -> Drawing:
    """Desenha gráfico de barras agrupadas vetorial comparando os 2 modelos (%)."""
    drawing = Drawing(490, 215)

    # Legenda no topo
    drawing.add(Rect(130, 195, 11, 9, fillColor=BLUE, strokeColor=None))
    drawing.add(String(146, 196, "Árvore de Decisão", fontName="Helvetica-Bold", fontSize=9, fillColor=SLATE_900))
    drawing.add(Rect(265, 195, 11, 9, fillColor=ORANGE, strokeColor=None))
    drawing.add(String(281, 196, "Regressão Logística", fontName="Helvetica-Bold", fontSize=9, fillColor=SLATE_900))

    bc = VerticalBarChart()
    bc.x = 45
    bc.y = 32
    bc.height = 148
    bc.width = 425
    bc.data = [
        [round(dt_m["prec"] * 100, 1), round(dt_m["rec"] * 100, 1), round(dt_m["f1"] * 100, 1), round(dt_m["acc"] * 100, 1)],
        [round(lr_m["prec"] * 100, 1), round(lr_m["rec"] * 100, 1), round(lr_m["f1"] * 100, 1), round(lr_m["acc"] * 100, 1)],
    ]
    bc.categoryAxis.categoryNames = ["Precisão", "Recall (Sensib.)", "F-Score (F1)", "Acurácia"]
    bc.categoryAxis.labels.fontName = "Helvetica-Bold"
    bc.categoryAxis.labels.fontSize = 9
    bc.categoryAxis.labels.dy = -4

    bc.valueAxis.valueMin = 0
    bc.valueAxis.valueMax = 110
    bc.valueAxis.valueStep = 20
    bc.valueAxis.labels.fontName = "Helvetica"
    bc.valueAxis.labels.fontSize = 8
    bc.valueAxis.labelTextFormat = "%d%%"
    bc.valueAxis.visibleGrid = True
    bc.valueAxis.gridStrokeColor = SLATE_200

    bc.bars[0].fillColor = BLUE
    bc.bars[0].strokeColor = None
    bc.bars[1].fillColor = ORANGE
    bc.bars[1].strokeColor = None
    bc.groupSpacing = 18
    bc.barSpacing = 4

    bc.barLabelFormat = "%.1f%%"
    bc.barLabels.nudge = 6
    bc.barLabels.fontName = "Helvetica-Bold"
    bc.barLabels.fontSize = 8
    bc.barLabels.fillColor = SLATE_900

    drawing.add(bc)
    return drawing


def make_confusion_matrix_table(title: str, m: dict, styles) -> Table:
    """Cria um card com Matriz de Confusão 2x2 formatada."""
    inner = Table(
        [
            ["Real \\ Previsto", "Gordura Elev. (+)", "Saudável (-)"],
            ["Gordura Elev. (+)", f"VP = {m['vp']}", f"FN = {m['fn']}"],
            ["Saudável (-)", f"FP = {m['fp']}", f"VN = {m['vn']}"],
        ],
        colWidths=[2.7 * cm, 2.7 * cm, 2.4 * cm],
        rowHeights=[0.65 * cm, 0.85 * cm, 0.85 * cm],
    )
    inner.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 1), (-1, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 7.5),
                ("FONTSIZE", (0, 1), (0, -1), 7.5),
                ("FONTSIZE", (1, 1), (-1, -1), 9.5),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BACKGROUND", (0, 0), (-1, 0), SLATE_100),
                ("BACKGROUND", (0, 1), (0, -1), SLATE_100),
                ("BACKGROUND", (1, 1), (1, 1), BLUE),
                ("TEXTCOLOR", (1, 1), (1, 1), colors.white),
                ("BACKGROUND", (2, 2), (2, 2), NAVY),
                ("TEXTCOLOR", (2, 2), (2, 2), colors.white),
                ("BACKGROUND", (2, 1), (2, 1), BLUE_LIGHT),
                ("TEXTCOLOR", (2, 1), (2, 1), NAVY),
                ("BACKGROUND", (1, 2), (1, 2), BLUE_LIGHT),
                ("TEXTCOLOR", (1, 2), (1, 2), NAVY),
                ("GRID", (0, 0), (-1, -1), 0.6, SLATE_200),
            ]
        )
    )

    summary = Paragraph(
        f"<b>VP:</b> {m['vp']} &nbsp;|&nbsp; <b>FP:</b> {m['fp']} &nbsp;|&nbsp; "
        f"<b>VN:</b> {m['vn']} &nbsp;|&nbsp; <b>FN:</b> {m['fn']}",
        ParagraphStyle("cmsum", parent=styles["Normal"], alignment=TA_CENTER, fontSize=8.5, textColor=SLATE_700),
    )

    card = Table(
        [
            [Paragraph(f"<b>{title}</b>", ParagraphStyle("cmhdr", parent=styles["Normal"], alignment=TA_CENTER, fontSize=9.5, textColor=SLATE_900))],
            [inner],
            [summary],
        ],
        colWidths=[8.2 * cm],
    )
    card.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.8, SLATE_200),
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ]
        )
    )
    return card


def make_print_block(filename: str, caption: str, instructions: str, styles, max_h_cm: float = 7.4) -> KeepTogether:
    """Insere o print real de relatorio/prints/ se existir, ou um quadro guia limpo."""
    img_path = PRINTS_DIR / filename
    elements = []

    if img_path.exists():
        img = Image(str(img_path))
        max_w = 16.8 * cm
        max_h = max_h_cm * cm
        iw, ih = img.drawWidth, img.drawHeight
        scale = min(max_w / iw, max_h / ih, 1.0)
        img.drawWidth = iw * scale
        img.drawHeight = ih * scale
        box = Table([[img]], colWidths=[17.4 * cm])
        box.setStyle(
            TableStyle(
                [
                    ("BOX", (0, 0), (-1, -1), 0.7, SLATE_200),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
    else:
        placeholder = Paragraph(
            f"<b>[Espaço reservado para captura de tela: relatorio/prints/{filename}]</b><br/>"
            f"<font color='#64748B' size='8.5'>{instructions}</font>",
            ParagraphStyle("ph", parent=styles["Normal"], alignment=TA_CENTER, fontSize=9, leading=13, textColor=SLATE_700),
        )
        box = Table([[placeholder]], colWidths=[17.4 * cm], rowHeights=[3.0 * cm])
        box.setStyle(
            TableStyle(
                [
                    ("BOX", (0, 0), (-1, -1), 1.0, SLATE_500),
                    ("BACKGROUND", (0, 0), (-1, -1), SLATE_50),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 12),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ]
            )
        )

    elements.append(box)
    elements.append(
        Paragraph(
            caption,
            ParagraphStyle("cap", parent=styles["Normal"], alignment=TA_CENTER, fontSize=8.3, textColor=SLATE_500, spaceBefore=3, spaceAfter=9),
        )
    )
    return KeepTogether(elements)


def add_page_number(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(SLATE_500)
    canvas.drawString(1.8 * cm, 1.1 * cm, "IFMG — Projeto Final de Sistemas de Apoio à Decisão (2026)")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Página {doc.page}")
    canvas.restoreState()


def build_pdf() -> None:
    if not CSV_EXPERIMENTOS.exists():
        raise FileNotFoundError(f"Arquivo de experimentos não encontrado: {CSV_EXPERIMENTOS}")

    df = pd.read_csv(CSV_EXPERIMENTOS)
    dt_m = compute_metrics(df, "Árvore de Decisão")
    lr_m = compute_metrics(df, "Regressão Logística")

    RELATORIO_DIR.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.8 * cm,
        title="Relatório — Projeto Final de Sistemas de Apoio à Decisão 2026",
    )

    styles = getSampleStyleSheet()
    s_inst = ParagraphStyle("inst", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.5, textColor=NAVY, spaceAfter=2)
    s_title = ParagraphStyle("title", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=16.5, leading=20, alignment=TA_LEFT, textColor=SLATE_900, spaceAfter=4)
    s_sub = ParagraphStyle("sub", parent=styles["Normal"], fontSize=10, leading=14, textColor=SLATE_500, spaceAfter=10)
    s_h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, textColor=NAVY, spaceBefore=14, spaceAfter=6)
    s_h3 = ParagraphStyle("h3", parent=styles["Heading3"], fontName="Helvetica-Bold", fontSize=10.5, textColor=SLATE_900, spaceBefore=10, spaceAfter=4)
    s_body = ParagraphStyle("body", parent=styles["Normal"], fontSize=9.8, leading=14.2, alignment=TA_JUSTIFY, textColor=SLATE_700, spaceAfter=6)
    s_bullet = ParagraphStyle("bullet", parent=s_body, leftIndent=14, bulletIndent=4, spaceAfter=4)

    story = []

    # -------------------------------------------------------------------------
    # Cabeçalho Acadêmico
    # -------------------------------------------------------------------------
    story.append(Paragraph("INSTITUTO FEDERAL DE MINAS GERAIS (IFMG) — SISTEMAS DE INFORMAÇÃO", s_inst))
    story.append(Paragraph("Projeto Final — Sistemas de Apoio à Decisão (2026)", s_title))
    story.append(
        Paragraph(
            "Sistema de Apoio à Decisão para Avaliação de Percentual de Gordura Corporal por Medidas Corporais "
            "(Comparação entre Árvore de Decisão e Regressão Logística)",
            s_sub,
        )
    )

    meta_table = Table(
        [
            [
                Paragraph("<b>Disciplina:</b> Sistemas de Apoio à Decisão (SAD)", styles["Normal"]),
                Paragraph(f"<b>Data:</b> {DATA_RELATORIO}", styles["Normal"]),
            ],
            [
                Paragraph(f"<b>Aluna:</b> {ALUNOS}", styles["Normal"]),
                Paragraph(f"<b>Código-Fonte:</b> <a href='{LINK_REPOSITORIO}' color='#1D4ED8'>{LINK_REPOSITORIO}</a>", ParagraphStyle("mrepo", parent=styles["Normal"], fontSize=8.3, leading=11)),
            ],
        ],
        colWidths=[8.7 * cm, 8.7 * cm],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), SLATE_50),
                ("BOX", (0, 0), (-1, -1), 0.8, SLATE_200),
                ("LINEABOVE", (0, 0), (-1, 0), 2.5, NAVY),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 6))

    # -------------------------------------------------------------------------
    # 1. Objetivos do Sistema
    # -------------------------------------------------------------------------
    story.append(Paragraph("1. Objetivos do Sistema", s_h2))
    story.append(
        Paragraph(
            "O Sistema de Apoio à Decisão (SAD) desenvolvido tem como objetivo auxiliar avaliadores físicos, "
            "academias e profissionais de saúde na <b>triagem preliminar do percentual de gordura corporal</b> "
            "utilizando apenas instrumentos acessíveis — uma <b>balança comum e uma fita métrica</b> —, "
            "dispensando equipamentos laboratoriais de alto custo como pesagem hidrostática, DEXA ou bioimpedância.",
            s_body,
        )
    )
    story.append(
        Paragraph(
            "<b>O que o sistema classifica:</b> a partir das medidas corporais do indivíduo, o SAD realiza uma "
            "classificação binária com ponto de corte em <b>20% de gordura corporal</b> (referência clínica da "
            "ACSM/ACE para composição corporal masculina):",
            s_body,
        )
    )
    story.append(
        Paragraph(
            "• <b>Classe 0 — Percentual Saudável (BodyFat &lt; 20%):</b> composição corporal dentro da faixa "
            "adequada, apta para manutenção ou rotina de treino padrão.",
            s_bullet,
        )
    )
    story.append(
        Paragraph(
            "• <b>Classe 1 — Gordura Elevada / Atenção (BodyFat ≥ 20%):</b> excesso de gordura corporal, "
            "indicando necessidade de protocolo direcionado à recomposição corporal e acompanhamento mais próximo.",
            s_bullet,
        )
    )
    story.append(
        Paragraph(
            "<b>Com base em quais dados:</b> o modelo recebe <b>6 medidas corporais simples</b> em padrão métrico "
            "brasileiro (kg e cm): <b>Idade (anos)</b>, <b>Peso Corporal (kg)</b>, <b>Altura (cm)</b>, "
            "<b>Circunferência do Pescoço (cm)</b>, <b>Circunferência do Abdômen/Cintura (cm)</b> e "
            "<b>Circunferência do Quadril (cm)</b>.",
            s_body,
        )
    )
    story.append(
        Paragraph(
            "<b>Técnicas empregadas e comparadas:</b> desenvolvido em Python com Streamlit, Scikit-Learn e Plotly, "
            "o sistema permite escolher explicitamente na interface entre duas técnicas supervisionadas vistas em aula: "
            "<b>Árvore de Decisão</b> (DecisionTreeClassifier com max_depth=4, exibindo as regras exatas "
            "\"SE ... ENTÃO ...\" em linguagem natural) e <b>Regressão Logística</b> (Pipeline com StandardScaler + "
            "LogisticRegression, exibindo gráfico de barras com a contribuição individual de cada medida corporal).",
            s_body,
        )
    )

    # -------------------------------------------------------------------------
    # 2. Base de Dados Selecionada
    # -------------------------------------------------------------------------
    story.append(Paragraph("2. Base de Dados Selecionada", s_h2))
    story.append(
        Paragraph(
            "Para o treinamento e validação dos modelos foi utilizada a base oficial pública "
            "<b>Body Fat Prediction Dataset</b> (<i>bodyfat.csv</i>), originada do estudo clássico de Penrose et al. "
            "(1985) / Roger W. Johnson (<i>Journal of Statistics Education</i>), cujo percentual real de gordura "
            "corporal (<i>BodyFat</i>) foi aferido por <b>pesagem hidrostática</b> (padrão-ouro laboratorial).",
            s_body,
        )
    )

    link_box = Table(
        [[Paragraph(f"<b>Link oficial da base de dados (Kaggle):</b><br/><a href='{KAGGLE_URL}' color='#1D4ED8'>{KAGGLE_URL}</a>", ParagraphStyle("lnk", parent=styles["Normal"], fontSize=9, leading=13))]],
        colWidths=[17.4 * cm],
    )
    link_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), BLUE_LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.7, BLUE_BORDER),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, BLUE),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(link_box)
    story.append(Spacer(1, 6))

    story.append(
        Paragraph(
            "<b>Pré-processamento aplicado (src/train.py):</b> os valores originais de peso (libras) e altura "
            "(polegadas) foram convertidos para <b>kg</b> e <b>cm</b>; a coluna <i>Density</i> foi removida para "
            "evitar vazamento de dados; 4 outliers extremos conhecidos da base original (ex.: gordura corporal 0% e "
            "altura inválida de 75 cm) foram removidos, restando <b>248 registros válidos</b> (130 saudáveis e 118 "
            "com gordura elevada). Foi aplicado split estratificado <b>80% treino (198 registros) / 20% teste "
            "(50 registros)</b>, do qual foram exportados <b>12 casos reais balanceados</b> (6 positivos e 6 negativos) "
            "para consulta externa na realização manual dos 24 testes.",
            s_body,
        )
    )

    # -------------------------------------------------------------------------
    # 3. Prints da Interface Gráfica
    # -------------------------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("3. Passo a Passo de Utilização da Interface Gráfica (Prints)", s_h2))
    story.append(
        Paragraph(
            "A interface gráfica em Streamlit foi estruturada em três abas: <i>Avaliação Corporal</i>, "
            "<i>Registro de Experimentos (Testes Manuais)</i> e <i>Sobre o Sistema e Base de Dados</i>. "
            "As figuras abaixo ilustram o fluxo completo de utilização:",
            s_body,
        )
    )

    story.append(
        make_print_block(
            "print1.png",
            "Figura 1: Formulário manual das 6 medidas corporais (kg/cm) e seletor explícito do método de classificação (Caso 12).",
            "Formulário preenchido.",
            styles,
            max_h_cm=7.2,
        )
    )
    story.append(
        make_print_block(
            "print2.png",
            "Figura 2: Resultado da avaliação pela Árvore de Decisão — card de classificação, indicadores auxiliares e Gauge Chart (83,3%).",
            "Resultado Árvore de Decisão.",
            styles,
            max_h_cm=7.2,
        )
    )
    story.append(
        make_print_block(
            "print3.png",
            "Figura 3: Explicabilidade em tempo real da Árvore de Decisão — regras exatas SE ... ENTÃO ... e caminho Raiz → Folha.",
            "Regras da Árvore de Decisão.",
            styles,
            max_h_cm=6.2,
        )
    )
    story.append(PageBreak())
    story.append(
        make_print_block(
            "print3b_arvore.png",
            "Figura 4: Visualização gráfica completa da Árvore de Decisão (max_depth=4) destacando em azul o caminho percorrido pelo Caso 12 até o nó folha (★).",
            "Diagrama visual da Árvore de Decisão.",
            styles,
            max_h_cm=6.8,
        )
    )
    story.append(
        make_print_block(
            "print4.png",
            "Figura 5: Resultado da avaliação pela Regressão Logística para o mesmo avaliado (Caso 12) — Gauge Chart em 89,9%.",
            "Resultado Regressão Logística.",
            styles,
            max_h_cm=7.0,
        )
    )
    story.append(
        make_print_block(
            "print5.png",
            "Figura 6: Explicabilidade da Regressão Logística (contribuição de cada medida corporal) e registro manual do gabarito real.",
            "Contribuições da Regressão Logística e botão Registrar Teste.",
            styles,
            max_h_cm=7.0,
        )
    )
    story.append(PageBreak())
    story.append(
        make_print_block(
            "print6.png",
            "Figura 7: Aba Registro de Experimentos (Testes Manuais) — progresso 24/24 (100%) e tabela comparativa de métricas.",
            "Topo da aba Registro de Experimentos.",
            styles,
            max_h_cm=6.2,
        )
    )
    story.append(
        make_print_block(
            "print7.png",
            "Figura 8: Matrizes de Confusão lado a lado (VP, FP, VN, FN), gráfico comparativo e análise automática gerados na interface.",
            "Matrizes de Confusão e gráfico comparativo.",
            styles,
            max_h_cm=7.2,
        )
    )
    story.append(
        make_print_block(
            "print8.png",
            "Figura 9: Histórico detalhado dos testes manuais registrados na sessão e botão de exportação da tabela final em CSV.",
            "Histórico dos testes e exportação CSV.",
            styles,
            max_h_cm=6.4,
        )
    )

    # -------------------------------------------------------------------------
    # 4. Resultados dos Experimentos Manuais (24 Testes)
    # -------------------------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("4. Resultados dos Experimentos Manuais (24 Testes)", s_h2))
    story.append(
        Paragraph(
            "Foram executados manualmente <b>24 testes pela interface gráfica</b> (12 casos reais balanceados × "
            "2 técnicas), sem automação. A classe positiva (1) corresponde a <b>Gordura Elevada / Atenção (≥ 20%)</b> "
            "e a classe negativa (0) corresponde a <b>Percentual Saudável (&lt; 20%)</b>.",
            s_body,
        )
    )

    story.append(Paragraph("4.1 Tabela Comparativa de Contagens e Métricas", s_h3))
    comp_data = [
        ["Método", "Testes", "VP", "FP", "VN", "FN", "Precisão", "Recall", "F-Score", "Acurácia"],
        [
            "Árvore de Decisão (max_depth=4)",
            str(dt_m["n"]),
            str(dt_m["vp"]),
            str(dt_m["fp"]),
            str(dt_m["vn"]),
            str(dt_m["fn"]),
            f"{dt_m['prec']:.4f} ({dt_m['prec']*100:.1f}%)",
            f"{dt_m['rec']:.4f} ({dt_m['rec']*100:.1f}%)",
            f"{dt_m['f1']:.4f} ({dt_m['f1']*100:.1f}%)",
            f"{dt_m['acc']*100:.1f}%",
        ],
        [
            "Regressão Logística (Scaler + LR)",
            str(lr_m["n"]),
            str(lr_m["vp"]),
            str(lr_m["fp"]),
            str(lr_m["vn"]),
            str(lr_m["fn"]),
            f"{lr_m['prec']:.4f} ({lr_m['prec']*100:.1f}%)",
            f"{lr_m['rec']:.4f} ({lr_m['rec']*100:.1f}%)",
            f"{lr_m['f1']:.4f} ({lr_m['f1']*100:.1f}%)",
            f"{lr_m['acc']*100:.1f}%",
        ],
    ]
    comp_table = Table(
        comp_data,
        colWidths=[4.9 * cm, 1.0 * cm, 0.75 * cm, 0.75 * cm, 0.75 * cm, 0.75 * cm, 2.35 * cm, 2.35 * cm, 2.35 * cm, 1.45 * cm],
    )
    comp_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 1), (8, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BACKGROUND", (0, 2), (-1, 2), SLATE_50),
                ("GRID", (0, 0), (-1, -1), 0.5, SLATE_200),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(comp_table)
    story.append(
        Paragraph(
            "<i>Fórmulas: Precisão = VP / (VP + FP) &nbsp;|&nbsp; Recall = VP / (VP + FN) &nbsp;|&nbsp; "
            "F-Score = 2 × (Precisão × Recall) / (Precisão + Recall) &nbsp;|&nbsp; Acurácia = (VP + VN) / Total.</i>",
            ParagraphStyle("frm", parent=styles["Normal"], fontSize=8, textColor=SLATE_500, spaceBefore=4, spaceAfter=8),
        )
    )

    story.append(Paragraph("4.2 Matrizes de Confusão Lado a Lado (VP, FP, VN, FN)", s_h3))
    cm_row = Table(
        [[
            make_confusion_matrix_table("Árvore de Decisão (12 testes)", dt_m, styles),
            make_confusion_matrix_table("Regressão Logística (12 testes)", lr_m, styles),
        ]],
        colWidths=[8.7 * cm, 8.7 * cm],
    )
    cm_row.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(cm_row)
    story.append(Spacer(1, 6))

    story.append(Paragraph("4.3 Comparativo Gráfico das Métricas (%)", s_h3))
    chart_wrap = Table([[make_comparison_chart(dt_m, lr_m)]], colWidths=[17.4 * cm])
    chart_wrap.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.7, SLATE_200),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(chart_wrap)
    story.append(Spacer(1, 8))

    analysis_box = Table(
        [[
            Paragraph(
                "<b>Síntese dos 24 experimentos manuais:</b> ambos os modelos atingiram a mesma <b>acurácia global de 83,3%</b> "
                "(10 acertos em 12 casos), revelando um trade-off clássico entre Precisão e Recall:<br/><br/>"
                "• <b>Regressão Logística — maior Precisão (100,0% vs. 83,3%):</b> não produziu nenhum Falso Positivo (FP = 0), "
                "classificando corretamente todos os 6 perfis saudáveis (VN = 6). Entretanto, teve 2 Falsos Negativos "
                "(Casos 02 e 10), resultando em Recall de 66,7% e F-Score de 80,0%. No conjunto de teste completo "
                "(50 registros), a Regressão Logística também manteve maior acurácia geral (78,0% vs. 74,0%).<br/>"
                "• <b>Árvore de Decisão — maior Recall (83,3% vs. 66,7%) e maior F-Score (83,3% vs. 80,0%):</b> identificou "
                "5 dos 6 casos de gordura corporal elevada (apenas 1 FN, no Caso 01, exatamente no limiar de 50,0%) e "
                "teve apenas 1 FP (Caso 05, cuja gordura real era 19,2%, muito próxima do corte de 20%).<br/>"
                "• <b>Conclusão:</b> na triagem de avaliação física, minimizar Falsos Negativos (maximizar Recall) evita "
                "deixar sem orientação indivíduos com excesso de gordura abdominal/visceral. A Árvore de Decisão oferece "
                "regras transparentes (SE Abdômen &gt; ...) ideais para explicar ao aluno, enquanto a Regressão Logística "
                "complementa o apoio à decisão com probabilidades contínuas e zero falsos alarmes.",
                ParagraphStyle("an", parent=styles["Normal"], fontSize=8.6, leading=12.4, alignment=TA_JUSTIFY, textColor=SLATE_900),
            )
        ]],
        colWidths=[17.4 * cm],
    )
    analysis_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), GREEN_BG),
                ("BOX", (0, 0), (-1, -1), 0.7, GREEN_BORDER),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, GREEN_DARK),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )

    story.append(PageBreak())
    story.append(
        KeepTogether(
            [
                Paragraph("4.4 Análise Comparativa das Técnicas", s_h3),
                analysis_box,
                Spacer(1, 6),
            ]
        )
    )

    # -------------------------------------------------------------------------
    # 4.5 Histórico Completo dos 24 Testes Manuais
    # -------------------------------------------------------------------------
    story.append(Paragraph("4.5 Histórico Completo dos 24 Testes Manuais Registrados", s_h3))

    hist_header = [
        "ID", "Hora", "Caso", "Método", "Id.", "Peso", "Alt.", "Pesc.", "Abd.", "Quad.",
        "Predição", "Prob.(+)", "Gabarito Real", "Res."
    ]
    hist_rows = [hist_header]
    row_styles = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.8),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("ALIGN", (3, 1), (3, -1), "LEFT"),
        ("ALIGN", (10, 1), (10, -1), "LEFT"),
        ("ALIGN", (12, 1), (12, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, SLATE_200),
        ("TOPPADDING", (0, 0), (-1, -1), 2.1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.1),
    ]

    for i, r in df.iterrows():
        row_idx = i + 1
        metodo_curto = "Árvore" if r["Método"] == "Árvore de Decisão" else "Reg. Logística"
        pred_curto = "Gord. Elevada" if "Elevada" in str(r["Predição"]) else "Saudável"
        gab_curto = "Gord. Elevada" if "Elevada" in str(r["Gabarito Real"]) else "Saudável"
        res_tag = str(r["Resultado"])

        hist_rows.append(
            [
                str(r["ID"]),
                str(r["Horário"]),
                str(r["Caso"]),
                metodo_curto,
                str(int(r["Idade"])),
                f"{float(r['Peso (kg)']):.1f}",
                f"{float(r['Altura (cm)']):.1f}",
                f"{float(r['Pescoço (cm)']):.1f}",
                f"{float(r['Abdômen (cm)']):.1f}",
                f"{float(r['Quadril (cm)']):.1f}",
                pred_curto,
                f"{float(r['Prob. Gordura Elevada (%)']):.1f}%",
                gab_curto,
                res_tag,
            ]
        )

        if row_idx % 2 == 0:
            row_styles.append(("BACKGROUND", (0, row_idx), (-2, row_idx), SLATE_50))

        # Cor da célula de resultado (VP/VN/FP/FN)
        tag_colors = {
            "VP": (GREEN_BG, GREEN_DARK),
            "VN": (BLUE_LIGHT, NAVY),
            "FP": (AMBER_BG, AMBER_DARK),
            "FN": (RED_BG, RED_DARK),
        }
        bg_c, fg_c = tag_colors.get(res_tag, (SLATE_100, SLATE_900))
        row_styles.append(("BACKGROUND", (13, row_idx), (13, row_idx), bg_c))
        row_styles.append(("TEXTCOLOR", (13, row_idx), (13, row_idx), fg_c))
        row_styles.append(("FONTNAME", (13, row_idx), (13, row_idx), "Helvetica-Bold"))

    hist_table = Table(
        hist_rows,
        colWidths=[
            0.65 * cm, 1.25 * cm, 1.20 * cm, 1.85 * cm, 0.65 * cm, 0.90 * cm,
            0.95 * cm, 0.90 * cm, 0.95 * cm, 0.95 * cm, 2.05 * cm, 1.15 * cm,
            2.15 * cm, 0.85 * cm,
        ],
    )
    hist_table.setStyle(TableStyle(row_styles))
    story.append(hist_table)
    story.append(Spacer(1, 4))

    # -------------------------------------------------------------------------
    # 5. Link para o Código-Fonte
    # -------------------------------------------------------------------------
    story.append(Paragraph("5. Código-Fonte Utilizado", s_h2))
    repo_box = Table(
        [[
            Paragraph(
                f"<b>Repositório do código-fonte completo</b> (src/train.py, app.py, requirements.txt, README.md e dados):<br/>"
                f"<a href='{LINK_REPOSITORIO}' color='#1D4ED8'>{LINK_REPOSITORIO}</a>",
                ParagraphStyle("repo", parent=styles["Normal"], fontSize=9.2, leading=14),
            )
        ]],
        colWidths=[17.4 * cm],
    )
    repo_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), BLUE_LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.7, BLUE_BORDER),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, BLUE),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(repo_box)

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"[OK] Relatório PDF gerado com sucesso em: {OUTPUT_PDF}")


if __name__ == "__main__":
    build_pdf()
