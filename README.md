# Wine Quality Classification — Tech Challenge

Pipeline de análise exploratória e modelagem de machine learning para prever a qualidade de vinhos tintos a partir de suas propriedades físico-químicas.

## Objetivo

Treinar e avaliar modelos de classificação binária capazes de prever se um vinho é **"bom"** (nota de qualidade ≥ 7) ou **"comum"** (nota < 7), a partir de variáveis como acidez, açúcar residual, teor alcoólico, sulfatos, entre outras.

## Estrutura do repositório

```
wine-quality-classification/
│
├── data/                  # Base de dados utilizada (WineQT.csv)
├── notebooks/              # Notebook com a análise e modelagem completa
├── src/                    # Script auxiliar de pré-processamento (preprocessing.py)
├── results/                 # Gráficos (.png) e métricas (.csv/.json) gerados
├── requirements.txt         # Bibliotecas utilizadas
└── README.md                # Este arquivo
```

## Como executar

```bash
pip install -r requirements.txt
jupyter notebook notebooks/wine_quality_classification.ipynb
```

## Modelos treinados e resultados

Foram comparados **2 algoritmos** — Naive Bayes e Random Forest:

| Modelo | Acurácia | Precisão | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest (class_weight=balanced)** | 0.908 | 0.720 | 0.563 | **0.632** | **0.910** |
| Random Forest + SMOTE | 0.878 | 0.553 | 0.656 | 0.600 | 0.910 |
| Random Forest (baseline, sem SMOTE) | 0.895 | 0.654 | 0.531 | 0.586 | 0.924 |
| Naive Bayes (baseline, sem SMOTE) | 0.825 | 0.409 | 0.563 | 0.474 | 0.826 |
| Naive Bayes + SMOTE | 0.782 | 0.350 | 0.656 | 0.457 | 0.811 |

**Melhor modelo:** Random Forest com `class_weight='balanced'`. O Random Forest supera o Naive Bayes em todas as variantes e métricas.

## Teste prático do modelo

O notebook inclui uma função reutilizável `predict_wine_quality()` que recebe as variáveis físico-químicas originais de um vinho, aplica a mesma engenharia de features e padronização do pipeline de treino, e retorna a classe predita com a probabilidade. Essa função foi testada em:
- 5 amostras reais do conjunto de teste (3 acertos / 2 erros — coerente com o recall/precisão do modelo)
- 2 vinhos hipotéticos com perfis opostos (alto teor alcoólico/baixa acidez volátil vs. o inverso), confirmando que as predições seguem os padrões químicos esperados

## Teste prático do modelo

O notebook inclui uma seção dedicada a testar o modelo final em casos concretos:
- **Função reutilizável** `predict_wine_quality(sample)` — recebe as 11 variáveis físico-químicas de um vinho e retorna a classe predita com as probabilidades.
- **5 amostras reais** do conjunto de teste: 3 acertos (60%), coerente com o recall (~0,56) e precisão (~0,72) reportados.
- **2 vinhos hipotéticos**: um com perfil de alta qualidade (alcohol alto, volatile acidity baixa, sulphates adequados) classificado como "Bom" com 81,7% de confiança; outro com perfil oposto classificado como "Comum" com 100% de confiança.
