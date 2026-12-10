# 01 – Logistic Regression from scratch

**Scopo esclusivamente didattico**: capire come si allena un classificatore binario con la discesa del gradiente, e che cosa cambia rispetto alla regressione lineare. Solo NumPy (più matplotlib per i grafici).

## Riferimento

Partire da [patrickloeber/MLfromscratch – logistic_regression.py](https://github.com/patrickloeber/MLfromscratch/blob/master/mlfromscratch/logistic_regression.py): stessa impostazione della lineare (classe con `fit`/`predict`, pesi e bias a zero, batch gradient descent con `lr` e `n_iters`). Va adattata per funzionare su dati reali (vedi sotto).

## Requisiti

Tutto vive in un unico notebook: [`notebooks/logistic_regression.ipynb`](notebooks/logistic_regression.ipynb). Niente `src/` né `tests/`.

### Modello
- Classe `LogisticRegression(lr=0.1, n_iters=1000, tol=None, l2=0.0)` con `fit(X, y)`, `predict_proba(X)` e `predict(X, threshold=0.5)`.
- **Commenti estesi** su ogni operazione: forma delle matrici, `z = X·w + b`, sigmoide, loss (binary cross-entropy), derivazione di `dw` e `db`, passo di aggiornamento.
- Una cella markdown che mette **a confronto con la lineare**: cosa cambia (sigmoide, loss) e cosa resta uguale (forma del gradiente `Xᵀ(ŷ − y) / n`). Spiegare perché con la sigmoide non si usa l'MSE (loss non convessa, gradienti che si annullano).
- Adattamenti rispetto al repo di partenza:
  - **sigmoide numericamente stabile** (niente overflow di `np.exp` per `z` molto negativi) e loss con `np.clip` sulle probabilità (niente `log(0)`);
  - `loss_history_`: cross-entropy a ogni iterazione, per plottare la convergenza;
  - `tol` opzionale: stop anticipato se la loss migliora meno di `tol`;
  - `l2` opzionale: regolarizzazione L2 (solo sui pesi, non sul bias). Mostrare cosa succede ai pesi senza L2 su dati **linearmente separabili** (crescono senza limite).

### Verifica del gradiente
- Funzione `numerical_gradient(loss_fn, w, eps=1e-5)` con differenze finite centrali e confronto con il gradiente analitico (errore relativo < 1e-6).
- È la stessa tecnica che si usa per controllare la backpropagation nelle reti neurali.

### Preprocessing e metriche
- Riusare `StandardScaler` e `train_test_split` della lineare (copiati nel notebook), con split **stratificato**.
- Implementare a mano: `confusion_matrix`, `accuracy`, `precision`, `recall`, `f1`, `log_loss`, `roc_curve` (soglie, FPR, TPR) e `roc_auc` (regola dei trapezi).

### Controlli di correttezza (al posto dei test)
- Celle con `assert`: su dati sintetici generati da un modello logistico noto (`w = [2, −1]`, `b = 0.5`, 20k righe) il modello ritrova i coefficienti (tolleranza 0.1).
- Coefficienti confrontati con `sklearn.linear_model.LogisticRegression(C=np.inf)` (senza regolarizzazione) sugli stessi dati (tolleranza 0.01).
  Nota: da scikit-learn 1.8 il parametro `penalty` è deprecato. Senza regolarizzazione si scrive `C=np.inf`, L1 si scrive `l1_ratio=1`.
- Tutte le metriche confrontate con quelle di `sklearn.metrics`.

### Esercizio
Dataset medio: **Spambase** (4.601 email, 57 feature numeriche, circa 39% spam). Si carica con `ucimlrepo.fetch_ucirepo(id=94)` oppure `sklearn.datasets.fetch_openml("spambase", version=1)`.
1. Caricamento e breve EDA (sbilanciamento delle classi, distribuzioni molto asimmetriche: provare `log1p`).
2. Split 80/20 stratificato, standardizzazione fittata **solo sul train**.
3. Training con il modello from scratch; grafico della loss; prova di 3 learning rate e di 3 valori di `l2`.
4. Valutazione sul test: matrice di confusione, precision, recall, F1, log-loss, curva ROC con AUC. Confronto con scikit-learn.
5. **Scelta della soglia**: grafico di precision e recall al variare della soglia. Una mail buona che finisce nello spam costa molto più di uno spam che passa: scegliere la soglia che tiene la precision ≥ 0.99 e commentare quanto recall si perde.
6. Le 10 parole con il peso più alto verso "spam" e verso "non spam".

## Criteri di completamento
- Il notebook gira dall'inizio alla fine senza errori (gli `assert` passano).
- Gradiente analitico ≈ gradiente numerico; AUC sul test entro 0.01 da quella di scikit-learn.
- Ogni cella del notebook ha una breve spiegazione in markdown.

## Estensione facoltativa
**Softmax regression** (multiclasse) su `sklearn.datasets.load_digits`: stessa classe con matrice dei pesi `W` (feature × classi), softmax e cross-entropy categorica. È esattamente l'ultimo strato di una rete neurale: vale la pena farla prima di arrivare al deep learning.

## Fuori scope
Mini-batch/SGD, ottimizzatori diversi dal gradient descent (Newton, L-BFGS), L1.
