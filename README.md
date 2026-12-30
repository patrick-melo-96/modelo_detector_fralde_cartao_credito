# Detecção de Fraude em Transações de Cartão de Crédito

Através da DIO em parceria com a Santander aprendi a como fazer um modelo para detecção de fraldes em transações com cartão de crédito.

## 1. O Problema e o Desbalanceamento

O conjunto de dados contém transações reais em que:
- `Time`: tempo decorrido entre a transação e a primeira transação da base.
- `Amount`: valor da transação.
- `V1` a `V28`: variáveis anonimizadas via PCA para proteção de privacidade.
- `Class`: variável alvo (`0` para transação normal, `1` para fraude).

Apenas **0,17%** das transações são fraudes e **99,83%** são normais. Por causa desse desbalanceamento severo, a **acurácia engana**: um modelo ingênuo que sempre prevê "normal" atinge mais de 99,8% de acurácia, mas falha em detectar qualquer fraude.

Por isso, a avaliação é focada na **classe de fraude (`Class = 1`)**, usando:
- **Recall**: proporção de fraudes reais que o modelo conseguiu capturar (prioridade para minimizar prejuízos).
- **Precisão (Precision)**: proporção de alertas de fraude que realmente eram fraudes (controla falsos alarmes).
- **F1-Score**: média harmônica entre Precisão e Recall.
- **Curva Precision-Recall (PR-AUC)**: mais informativa que a curva ROC em cenários altamente desbalanceados.

## 2. Preparação dos Dados

1. **Coleta direta via URL**: o dataset é carregado com `pd.read_csv()` a partir do link oficial (`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`), sem versionar o arquivo CSV no repositório (limite de 100 MB do GitHub).
2. **Transformação logarítmica**: criação da coluna `Amount_log = np.log1p(df["Amount"])` para reduzir a assimetria extrema nos valores das transações, removendo a coluna `Amount` original.
3. **Divisão estratificada**: separação em treino (80%) e teste (20%) com `stratify=y` e `random_state=42`, garantindo que a mesma proporção de 0,17% de fraudes seja mantida em ambos os conjuntos.
4. **Padronização**: aplicação do `StandardScaler` para colocar as variáveis na mesma escala (essencial para a Regressão Logística).

## 3. Comparação entre os Modelos

Foram treinados e comparados três modelos no limiar padrão (`0.5`), avaliando a classe de fraude:

| Modelo | Recall (Fraude) | Precisão (Fraude) | F1-Score (Fraude) | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | *[preencher após rodar]* | *[preencher após rodar]* | *[preencher após rodar]* | *[preencher após rodar]* |
| **Random Forest (`class_weight="balanced"`)** | *[preencher após rodar]* | *[preencher após rodar]* | *[preencher após rodar]* | *[preencher após rodar]* |
| **XGBoost (`scale_pos_weight`)** | *[preencher após rodar]* | *[preencher após rodar]* | *[preencher após rodar]* | *[preencher após rodar]* |

## 4. Limiar de Decisão e Análise SHAP

- **Pipeline e GridSearchCV**: a padronização e o modelo de Regressão Logística foram encapsulados em um `Pipeline` do scikit-learn e otimizados com `GridSearchCV` (`scoring="recall"`, validação cruzada em 3 folds).
- **Limiar de decisão escolhido (`0.3`)**: reduzir o ponto de corte de `0.5` para `0.3` aumenta a sensibilidade (Recall) do modelo na detecção de fraudes, aceitando um leve aumento nos falsos positivos para evitar que transações fraudulentas passem despercebidas.
- **Explicabilidade (SHAP)**: foi utilizado o `shap.TreeExplainer` sobre o modelo XGBoost para gerar:
  - `summary_plot`: identifica as variáveis (como `V14`, `V17`, `V12` e `V10`, a confirmar na execução) que mais empurram a probabilidade para fraude ou transação normal.
  - `waterfall`: explica individualmente por que uma transação fraudulenta específica do conjunto de teste foi classificada como fraude.

## 5. O que Mudou em Relação ao que a Expert Fez

- Inclusão do cálculo automático da proporção `scale_pos_weight` no XGBoost com base na distribuição real do conjunto de treino (`y_train`).
- Consolidação automática das métricas de interesse (`Recall`, `Precision`, `F1` e `PR-AUC`) em uma tabela comparativa (`results_df`) para facilitar a leitura.
- Adição de explicação individual (`waterfall plot`) via SHAP para uma fraude real do conjunto de teste, complementando o gráfico de impacto global.

## Como Executar

1. Abra o notebook no Google Colab ou ambiente Jupyter local.
2. Instale as dependências caso necessário: `pip install xgboost shap scikit-learn pandas numpy matplotlib seaborn`.
3. Execute todas as células em ordem. Os dados serão baixados automaticamente da URL oficial.
