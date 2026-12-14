# Detecção de Fraude em Cartão de Crédito com Machine Learning

Projeto de classificação binária para identificar transações fraudulentas em dados reais de cartão de crédito, cobrindo da exploração inicial à explicabilidade do modelo com SHAP.

---

## 1. O Problema e o Desafio do Desbalanceamento

Na base utilizada, **99,83% das transações são legítimas (`Class = 0`)** e apenas **0,17% são fraudes (`Class = 1`)**. Em um cenário tão desbalanceado, a **acurácia engana**: um modelo que classifica todas as transações como normais atinge 99,83% de acurácia, mas deixa passar 100% das fraudes e não tem valor prático.

Por isso, a avaliação é centrada exclusivamente na **classe de fraude (`1`)**:

* **Recall (Revocação):** mede a proporção de fraudes reais que o modelo conseguiu capturar. É a métrica prioritária, já que deixar uma fraude passar gera prejuízo direto.
* **Precisão:** mede quantas transações bloqueadas como fraude eram realmente fraudulentas, controlando o impacto de falsos positivos em clientes legítimos.
* **F1-Score:** equilibra precisão e recall em um único indicador.
* **Curva Precision-Recall (PR-AUC):** mais informativa que a curva ROC para classes raras, pois não é inflada pela grande quantidade de verdadeiros negativos.

---

## 2. Base de Dados e Preparação

Os dados são carregados diretamente pela URL pública da base (`creditcard.csv`), sem versionar o arquivo no repositório por ultrapassar o limite de 100 MB do GitHub. As colunas `V1` a `V28` já vêm transformadas por PCA para preservar a privacidade dos titulares, restando `Time`, `Amount` e o alvo `Class`.

Etapas aplicadas na preparação:

1. **Verificação de integridade:** checagem de dimensões, tipos de dados, valores nulos e proporção exata das classes.
2. **Transformação logarítmica do valor:** criação da variável `Amount_log = np.log1p(Amount)` (removendo `Amount` original) para reduzir a assimetria causada por transações de valores muito altos, sem risco de erro para valores iguais a zero.
3. **Separação estratificada:** divisão em treino (80%) e teste (20%) com `train_test_split(..., stratify=y, random_state=42)`, preservando os 0,17% de fraude em ambos os conjuntos.
4. **Padronização sem vazamento de dados (data leakage):** uso do `StandardScaler` ajustado exclusivamente no conjunto de treino (`fit_transform`) e aplicado ao teste (`transform`), e encapsulado em `Pipeline` durante a validação cruzada.

---

## 3. Comparação entre Modelos (Classe de Fraude)

Foram treinados e comparados três algoritmos com tratamento de peso para a classe minoritária. Substitua os valores abaixo pelos resultados exatos impressos na execução do seu notebook:

* **Regressão Logística (`class_weight='balanced'`):** usada como baseline linear e interpretável — Recall: `[preencher]`, Precisão: `[preencher]`, F1-Score: `[preencher]`.
* **Random Forest (`class_weight='balanced'`):** ensemble baseado em árvores para capturar relações não lineares — Recall: `[preencher]`, Precisão: `[preencher]`, F1-Score: `[preencher]`.
* **XGBoost (`scale_pos_weight` proporcional ao desbalanceamento):** gradient boosting ajustado para priorizar a detecção de fraudes — Recall: `[preencher]`, Precisão: `[preencher]`, F1-Score: `[preencher]`.

Além do `classification_report`, o notebook plota lado a lado a **Curva ROC** e a **Curva Precision-Recall** de todos os modelos.

---

## 4. Pipeline, Otimização e Limiar de Decisão

O modelo vencedor (XGBoost) foi integrado a um `Pipeline` do `scikit-learn` com `StandardScaler` e otimizado com `GridSearchCV` usando `StratifiedKFold` e `scoring='recall'`.

Em vez de manter o corte padrão de **0,5**, o limiar de decisão foi reduzido para **0,3** sobre as probabilidades previstas (`predict_proba`):

* **Limiar 0,5:** Recall `[preencher]`, Precisão `[preencher]`, F1-Score `[preencher]`.
* **Limiar 0,3:** Recall `[preencher]`, Precisão `[preencher]`, F1-Score `[preencher]`.

A redução do limiar aumenta a sensibilidade do modelo para capturar mais fraudes reais, aceitando um aumento controlado de alertas falsos positivos que podem passar por validação secundária.

---

## 5. Explicabilidade com SHAP

Para evitar um modelo "caixa-preta", foram geradas visualizações de importância global do XGBoost e explicações com `shap.TreeExplainer` sobre uma amostra do conjunto de teste (todas as fraudes reais + 500 transações normais):

* **Summary Plot (visão global):** evidencia quais componentes PCA (tipicamente variáveis como `V14`, `V12`, `V17` e `V4`, além de `Amount_log`) mais elevam ou reduzem a probabilidade de fraude.
* **Waterfall Plot (visão local):** detalha, para uma transação específica classificada como fraude, exatamente quanto cada variável contribuiu para empurrar a pontuação acima do valor base até a decisão final.

---

## 6. Evoluções em Relação à Aula Base

Além do pipeline principal proposto nas aulas, foram adicionadas as seguintes melhorias:

* **Comparação direta entre Undersampling e Oversampling:** inclusão de um experimento com `ImbPipeline` (`imbalanced-learn`) comparando `RandomUnderSampler + XGBoost` e `SMOTE + XGBoost`, garantindo que a reamostragem ocorra apenas nos dados de treino, sem contaminar o teste.
* **Balanceamento nativo no XGBoost:** cálculo automático de `scale_pos_weight` a partir da razão entre transações normais e fraudulentas no treino.
* **SHAP otimizado para execução no Colab:** seleção estratificada da amostra de explicação para manter todas as fraudes do teste sem estourar memória ou tempo de execução.

---

## 7. Como Executar o Projeto

1. Abra o arquivo `deteccao_fraude_cartao_credito.ipynb` no **Google Colab** (ou em um ambiente Jupyter local com Python 3.10+).
2. Execute todas as células em ordem (**Ambiente de execução → Reiniciar sessão e executar tudo**).
3. A primeira célula instala automaticamente as dependências extras (`shap`, `xgboost` e `imbalanced-learn`) e a base é baixada em memória direto pela URL oficial.
