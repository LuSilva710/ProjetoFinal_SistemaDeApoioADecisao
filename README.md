# Sistema de Apoio à Decisão (SAD) — Avaliação de Gordura Corporal por Medidas Corporais

Projeto Final da disciplina de **Sistemas de Apoio à Decisão (IFMG — 2026)** desenvolvido por **Ludmila Silva** em **Python** com **Streamlit**, **Scikit-Learn** e **Plotly**.

O sistema realiza a **triagem do percentual de gordura corporal utilizando apenas medidas fáceis de fita métrica e balança comum** (6 atributos simples em `kg` e `cm`), classificando o perfil em **Percentual Saudável** (`< 20%`) ou **Gordura Elevada / Atenção** (`≥ 20%`) e comparando de forma explicável duas técnicas supervisionadas:

- **Árvore de Decisão** (`DecisionTreeClassifier`, `max_depth=4`)
- **Regressão Logística** (`Pipeline` com `StandardScaler` + `LogisticRegression`)

---

## Prévia da Interface

### 1. Formulário Manual e Escolha Explícita do Método
![Formulário manual das 6 medidas corporais](relatorio/prints/print1.png)

### 2. Resultado e Explicabilidade — Árvore de Decisão (`SE ... ENTÃO ...` + Árvore Visual)
![Resultado da Árvore de Decisão com Gauge Chart](relatorio/prints/print2.png)
![Regras exatas percorridas pela Árvore de Decisão](relatorio/prints/print3.png)
![Visualização gráfica da Árvore de Decisão com caminho destacado](relatorio/prints/print3b_arvore.png)

### 3. Explicabilidade — Regressão Logística e Registro Manual
![Contribuição das variáveis na Regressão Logística](relatorio/prints/print5.png)

### 4. Comparativo dos 24 Testes Manuais (Matrizes de Confusão e Métricas)
![Matrizes de Confusão e Comparativo de Desempenho](relatorio/prints/print7.png)

---

## Resultados dos 24 Testes Manuais (12 Casos × 2 Métodos)

| Método | Testes | VP | FP | VN | FN | Precisão | Recall | F-Score (F1) | Acurácia |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Árvore de Decisão** (`max_depth=4`) | 12 | 5 | 1 | 5 | 1 | 83,3% | **83,3%** | **83,3%** | 83,3% |
| **Regressão Logística** (`Scaler + LR`) | 12 | 4 | 0 | 6 | 2 | **100,0%** | 66,7% | 80,0% | 83,3% |

- Relatório completo em PDF: [`relatorio/Relatorio_ProjetoFinal_SAD.pdf`](relatorio/Relatorio_ProjetoFinal_SAD.pdf)
- Registro completo dos 24 testes em CSV: [`data/experimentos_gordura_corporal_sad.csv`](data/experimentos_gordura_corporal_sad.csv)

---

## Base de Dados Oficial

- **Nome:** Body Fat Prediction Dataset (Penrose et al., 1985 / Roger W. Johnson — *Journal of Statistics Education*)
- **Link oficial no Kaggle:** https://www.kaggle.com/datasets/fedesoriano/body-fat-prediction-dataset
- **Padrão-ouro do alvo:** percentual real de gordura corporal (`BodyFat`) determinado por **pesagem hidrostática**.
- **Variáveis de entrada selecionadas (6 medidas simples convertidas para `kg` e `cm`):**
  1. `Age` — Idade (anos)
  2. `Weight_kg` — Peso Corporal (kg)
  3. `Height_cm` — Altura (cm)
  4. `Neck` — Circunferência do Pescoço (cm)
  5. `Abdomen` — Circunferência do Abdômen / Cintura (cm)
  6. `Hip` — Circunferência do Quadril (cm)
- **Alvo binário (`target`) a partir de `BodyFat`:**
  - `BodyFat < 20%` → **`0` (`Percentual Saudável`)**
  - `BodyFat ≥ 20%` → **`1` (`Gordura Elevada / Atenção`)**
  *(A coluna `Density` da base original não é utilizada como entrada para evitar vazamento de dados.)*

---

## Estrutura do Projeto

```text
ProjetoFinal_SAD/
├── app.py                                       # Interface gráfica em Streamlit
├── requirements.txt                             # Dependências Python do projeto
├── README.md                                    # Documentação, prévias e instruções
├── src/
│   └── train.py                                 # Pipeline de conversão (kg/cm), limpeza, treino e exportação
├── data/
│   ├── bodyfat.csv                              # Base oficial Body Fat Prediction Dataset
│   ├── casos_teste_manual.csv                   # 12 casos reais balanceados (6 classe 0 e 6 classe 1)
│   └── experimentos_gordura_corporal_sad.csv    # Histórico exportado dos 24 testes manuais
├── models/
│   ├── decision_tree.joblib                     # Modelo treinado da Árvore de Decisão (max_depth=4)
│   ├── logistic_regression.joblib               # Pipeline treinado da Regressão Logística
│   └── metadata.json                            # Estatísticas de limpeza e métricas de referência
└── relatorio/
    ├── Relatorio_ProjetoFinal_SAD.pdf           # Relatório final em PDF
    ├── gerar_pdf.py                             # Script gerador do relatório em PDF
    └── prints/                                  # Capturas de tela da interface gráfica
```

---

## Instalação e Execução

### 1. Criar e ativar o ambiente virtual

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Instalar as dependências

```bash
pip install -r requirements.txt
```

### 3. Executar o pipeline de treinamento (opcional — modelos já incluídos em `models/`)

```bash
python src/train.py
```

### 4. Iniciar a interface gráfica (Streamlit)

```bash
streamlit run app.py
```

Acesse no navegador: `http://localhost:8501`.

---

## Roteiro para os 24 Testes Manuais (12 Casos × 2 Métodos)

1. Consulte externamente `data/casos_teste_manual.csv`.
2. Na aba **Avaliação Corporal**, selecione **Árvore de Decisão**, insira as 6 medidas do `Caso 01` e clique em **Executar Avaliação Corporal**.
3. Informe o **Gabarito Real** (coluna `Gabarito` do CSV) e clique em **Registrar Teste**.
4. Mude o método para **Regressão Logística** com os mesmos valores, clique em **Executar Avaliação Corporal**, informe o mesmo gabarito e clique em **Registrar Teste**.
5. Repita para todos os 12 casos (24 testes manuais) e consulte a aba **Registro de Experimentos (Testes Manuais)** para visualizar VP, FP, VN, FN, Precisão, Recall, F-Score e exportar o CSV.
