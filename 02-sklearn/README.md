# 02 – Logistic Regression con scikit-learn

Da qui in poi si usa `sklearn` (la sezione 01 era solo didattica). Per ora c'è un solo problema; questo file contiene i requisiti comuni, validi anche per eventuali problemi futuri.

## Requisiti comuni

**Dati**
- Download da UCI con `ucimlrepo` (`fetch_ucirepo(id=...)`), con copia locale in `data/raw/` in formato Parquet, per non riscaricare ogni volta.
- Il dataset è piccolo (30k righe): niente `SAMPLE_SIZE`, si lavora sempre sul dataset completo.

**Codice**
- La pipeline (`Pipeline` + `ColumnTransformer`: imputazione, scaling, one-hot) è definita in `src/pipeline.py`, **non** solo nel notebook: verrà riusata identica nella sezione 03.
- Il codice in `src/` deve girare anche con **scikit-learn 1.4** (versione del container SageMaker, vedi linear regression): evitare API introdotte dopo, e usare per la regolarizzazione solo `C` (la sintassi con `penalty`/`l1_ratio` è cambiata tra le versioni).
- Caricamento e preparazione dei dati in `src/data.py`; calcolo delle motivazioni di ogni decisione in `src/explain.py`; metriche di equità in `src/fairness.py`. Anche questi verranno riusati in produzione.
- Split train/validation/test **stratificato** 70/15/15, seed 42, fissato e documentato. Il validation serve per scegliere la soglia; il test si guarda solo alla fine.

**Notebook**
- `01_eda.ipynb`: qualità dei dati, sbilanciamento del target, valori non documentati, correlazioni, tasso di insolvenza per ogni feature, decisioni di pulizia motivate.
- `02_modeling.ipynb`:
  - baseline: `DummyClassifier` (classe più frequente) e una **regola semplice di business** (vedi README del problema);
  - `LogisticRegression` senza regolarizzazione (`C=np.inf`) → L2 con `C` scelto con CV (`GridSearchCV` sull'**intera pipeline**, così scaling e one-hot si rifanno dentro ogni fold) → L1 (`l1_ratio=1`, solver `saga`) per vedere quali feature vengono azzerate;
  - gestione dello sbilanciamento: `class_weight="balanced"` contro nessun peso, con l'effetto su probabilità, AUC e soglia ottimale;
  - **calibrazione**: curva di calibrazione e Brier score. Spiegare perché `class_weight` rovina la calibrazione e quando serve `CalibratedClassifierCV`;
  - metriche: ROC-AUC, PR-AUC (average precision), log-loss e Brier su test, più 5-fold CV stratificata sul train;
  - **scelta della soglia in base al costo** sul validation, poi metriche alla soglia scelta sul test;
  - interpretazione: coefficienti come **odds ratio** (`exp(coef)`) sulle feature standardizzate;
  - una cella finale "Limiti del modello logistico su questo problema" (interazioni, non linearità: anticipa la sezione degli alberi).
- `03_fairness.ipynb`: analisi di equità del modello scelto (vedi README del problema).

**Output**
- `artifacts/model.joblib`.
- `artifacts/metrics.json`: metriche, soglia scelta, costo atteso, metriche di equità, versione dei dati (hash del file).
- Il modello scelto deve battere entrambe le baseline sul **costo atteso** al test.

## Problemi

| Cartella | Problema |
|---|---|
| [`p1-credit-default`](p1-credit-default/) | Rischio di insolvenza dei clienti di carte di credito |
