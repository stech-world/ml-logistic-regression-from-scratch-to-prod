# Logistic Regression

Secondo algoritmo della raccolta, dopo [`linear-regression`](../linear-regression/). Si passa dalla **regressione** (prevedere un numero) alla **classificazione** (prevedere una probabilità e poi una decisione).

## Perché la logistica dopo la lineare

- Il modello è lo stesso `X·w + b` della lineare, passato in una **sigmoide**. La loss diventa la **cross-entropy** invece dell'MSE, e il gradiente ha la stessa forma: `Xᵀ(ŷ − y) / n`.
- Concetti nuovi: probabilità e calibrazione, soglia di decisione, matrice di confusione, precision/recall, ROC-AUC e PR-AUC, classi sbilanciate, costo degli errori.
- È il ponte verso il deep learning: una regressione logistica è **un neurone** con attivazione sigmoide. La versione multiclasse (softmax + cross-entropy) è l'ultimo strato di ogni rete di classificazione e di ogni LLM.

## Struttura

```
logistic-regression/
├── 01-from-scratch/          # algoritmo implementato a mano + esercizio su Spambase
├── 02-sklearn/
│   └── p1-credit-default/    # studio in notebook del problema
└── 03-production/
    └── p1-credit-default/    # decisioni di credito real-time su AWS, con governance del modello
```

## Il problema

| | P1 – Insolvenza carte di credito |
|---|---|
| Dataset | [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (UCI, Taiwan 2005) |
| Righe | 30.000 |
| Feature | 23 (limite di credito, dati anagrafici, storico di 6 mesi di pagamenti ed estratti conto) |
| Target | insolvenza il mese successivo (sì/no, circa 22% positivi) |
| Caso d'uso | il cliente chiede un aumento del fido dall'app: decisione immediata con le **motivazioni** |
| Produzione | **real-time con governance**: spiegazioni per ogni decisione, controllo di equità, test in shadow del nuovo modello, monitoraggio sulle insolvenze reali |

**Perché non `inria-soda/tabular-benchmark`**: il benchmark contiene questo dataset (`clf_cat/default-of-credit-card-clients.csv`), ma con le classi ribilanciate artificialmente. Qui serve lo sbilanciamento originale, perché è uno degli argomenti centrali della classificazione.

## Ordine consigliato

1. `01-from-scratch` → sigmoide, cross-entropy, gradiente e metriche implementati a mano.
2. `02-sklearn/p1-credit-default` → EDA, sbilanciamento, scelta della soglia, interpretazione, equità.
3. `03-production/p1-credit-default` → riusare la pipeline della sezione 2 in cloud.

## Ambiente

```bash
uv sync        # crea .venv con le dipendenze di pyproject.toml
uv run jupyter lab
```
