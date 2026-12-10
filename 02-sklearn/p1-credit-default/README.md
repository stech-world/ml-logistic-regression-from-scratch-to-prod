# P1 – Insolvenza carte di credito (studio)

**Contesto**: una banca vuole decidere in automatico le richieste di aumento del fido fatte dall'app. Per ogni richiesta stima la probabilità che il cliente diventi insolvente il mese successivo, decide (approva/rifiuta) e deve saper **motivare** la decisione al cliente e al regolatore.

**Dataset**: [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), UCI id `350`: 30.000 clienti di una banca di Taiwan, aprile–settembre 2005, 23 feature.

**Target**: `default payment next month` (1 = insolvente), circa 22% positivi.

## Note sul dataset (da verificare in EDA)
- `ucimlrepo` restituisce colonne `X1…X23`: rinominarle in `data.py` con i nomi originali (`LIMIT_BAL`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`, `PAY_0`, `PAY_2`…`PAY_6`, `BILL_AMT1…6`, `PAY_AMT1…6`).
- `EDUCATION` e `MARRIAGE` contengono codici non documentati (es. `0`, `5`, `6`): decidere come raggrupparli e motivare la scelta.
- `PAY_*` mescola stati (`-2` nessun consumo, `-1` pagato per intero, `0` credito revolving) e mesi di ritardo (`1…9`): valutare se trattarli come numerici, categorici o con una feature "ha mai ritardato".
- Importi in dollari di Taiwan (NT$).

## Domande a cui rispondere
- Quali feature pesano di più sul rischio? Lo storico dei ritardi domina? Quanto aggiungono gli importi?
- **Costo degli errori**: un falso negativo (fido concesso a chi diventa insolvente) costa circa **5 volte** un falso positivo (cliente buono rifiutato, margine perso). Con quale soglia si minimizza il costo atteso? Quanto è lontana da 0.5 e perché?
- Il modello batte la **regola semplice** "rifiuta se il cliente è in ritardo di 2 o più mesi nell'ultimo estratto conto" (`PAY_0 >= 2`)? Confrontarli esplicitamente sul costo.
- Le probabilità sono affidabili (calibrate)? Una banca le userebbe anche per stimare le perdite attese, non solo per decidere.

## Equità (`03_fairness.ipynb`)
Un modello di credito che discrimina è un problema legale, non solo tecnico. Implementare a mano in `src/fairness.py`, senza librerie esterne:
- per gruppo (`SEX`; fasce di `AGE`: < 30, 30–50, > 50): tasso di approvazione, TPR, FPR, precision;
- **disparate impact** (rapporto tra i tassi di approvazione, regola dei 4/5: ≥ 0.8) ed **equal opportunity difference** (differenza di TPR);
- confronto tra quattro varianti: nessun attributo protetto, `+ SEX`, `+ AGE`, `+ SEX + AGE`. Per ognuna: AUC, costo e metriche di equità. Le metriche del modello migliorano davvero? E l'equità? (Per `AGE` ricordare che la logistica la usa come una retta.)
- **proxy**: con le sole feature del modello, quanto bene si prevede il sesso o la fascia d'età (AUC di una logistica "sonda")? Quali feature fanno da proxy? È il motivo per cui togliere la feature protetta non basta.
- equità al variare della soglia: in quale intervallo di soglie la regola dei 4/5 è rispettata?

## Spiegazioni delle decisioni (`src/explain.py`)
- Funzione `reason_codes(pipeline, X, top_k=3)` che restituisce per ogni cliente le 3 feature che hanno spinto di più verso il rifiuto, con il loro contributo `coef × valore_standardizzato`.
- Per un modello lineare questo contributo coincide con il valore **SHAP** (con feature indipendenti): scriverlo nel notebook, perché è il collegamento con la spiegabilità dei modelli complessi.
- Mostrare le motivazioni per 5 clienti rifiutati, in frasi leggibili (es. "ritardo di 2 mesi sull'ultimo estratto conto").

## Vincoli che arrivano dalla produzione (sezione 03)
- Le feature devono essere disponibili **al momento della richiesta**: tutto lo storico dei 6 mesi precedenti, niente del mese successivo.
- Definire lo schema di input della richiesta (nomi, tipi, range validi, codici categorici ammessi): servirà per la validazione dell'API.
- La soglia scelta fa parte del modello: va salvata nell'artefatto, non scritta nel codice di serving.

## Struttura
```
notebooks/   01_eda.ipynb, 02_modeling.ipynb, 03_fairness.ipynb
src/         data.py, pipeline.py, explain.py, fairness.py, evaluation.py
data/        raw/ (non versionata)
artifacts/   model.joblib, metrics.json
```

I notebook usano direttamente pandas e scikit-learn (caricamento, split, metriche, composizione della `Pipeline`,
lettura dei coefficienti con `pipeline["clf"].coef_` e `feature_names_in_`). In `src/` resta solo ciò che deve essere
identico in training e in produzione: costanti dei dati (`data.py`), feature, preprocessing e schema (`pipeline.py`),
costo atteso degli errori (`evaluation.py`, non previsto: serve al quality gate della sezione 03), motivazioni
(`explain.py`) e metriche di equità (`fairness.py`).

**Ordine di esecuzione**: `01` → `02` → `03`. Il notebook 02 riscrive `metrics.json` da zero; il 03 vi aggiunge la
sezione `fairness`, quindi va rieseguito ogni volta che si riesegue il 02.

`model.joblib` è un dizionario: `pipeline` (la `Pipeline` di scikit-learn), `threshold`, `cost_fn`, `cost_fp`,
`input_fields`, `C`, `data_version` e altri metadati.
