# P1 – Insolvenza carte di credito (produzione, real-time con governance)

**Scenario**: il cliente chiede un aumento del fido dall'app. Il backend chiama un'API con i dati del cliente e riceve subito la decisione, la probabilità di insolvenza e le motivazioni. Il team rischi deve poter dimostrare che il modello è accurato, equo e sotto controllo, e rilasciare nuove versioni senza rischi.

## Requisiti

**Training e tracciamento**
- SageMaker Pipeline: preprocess → train → evaluate → condizione → registrazione nel Model Registry (approvazione manuale in `prod`).
- Il dataset UCI è piccolo: il preprocess lo scarica, applica `data.py` della sezione 02 e scrive gli split Parquet su S3. Tenere da parte il 10% più recente come "richieste future" per la simulazione (vedi Monitoraggio). Il dataset non ha date: usare l'ordine delle righe e documentare il limite.
- **MLflow gestito su SageMaker**: training ed evaluation registrano parametri, metriche, soglia, metriche di equità e artefatti. La versione nel Model Registry rimanda alla run MLflow. Verificare il costo del tracking server: si paga per ora di accensione, quindi va spento quando non serve (o usare l'opzione serverless se disponibile).

**Condizione di registrazione (quality gate)**
- Lo step di evaluation produce `evaluation.json` con AUC, costo atteso alla soglia scelta e metriche di equità (riusa `fairness.py`).
- Il modello si registra solo se **tutte** le condizioni passano: AUC ≥ soglia, costo ≤ costo della regola `PAY_0 >= 2`, disparate impact ≥ 0.8 per `SEX` e fasce d'età.
- Un modello bloccato per equità invia una mail che dice quale gruppo ha fallito.

**Serving**
- Endpoint su istanza (`ml.t2.medium` o simile; serve un'istanza per il data capture e lo shadow test) con data capture attivo.
- `inference.py` personalizzato: validazione input, output
  `{"decision": "approve"|"reject", "default_probability": float, "reasons": [{"feature": str, "contribution": float, "text": str}], "model_version": str, "request_id": str}`.
- `reasons` usa `explain.py` della sezione 02 e la soglia letta dall'artefatto del modello.
- API: stesso pattern della linear regression p1 (API Gateway + Lambda + API key). Riusare il codice dove possibile; non è il focus di questo progetto.

**Shadow test (champion/challenger)**
- Una nuova versione approvata si mette prima in **shadow**: riceve una copia del 100% del traffico, ma le risposte al cliente arrivano solo dal modello in produzione (Terraform: `shadow_production_variants` nella endpoint config).
- Script `scripts/compare_shadow.py`: dalle richieste catturate di entrambi i modelli calcola il tasso di accordo sulle decisioni, la differenza nel tasso di approvazione totale e per gruppo, e la distribuzione delle probabilità. Report su S3.
- Promozione (shadow → produzione) e scarto documentati nel README, con i comandi `make`.

**Monitoraggio**
- **Drift** delle feature in ingresso: riusare l'approccio PSI della linear regression p1.
- **Qualità del modello con ground truth**: nella realtà l'esito (insolvente o no) arriva un mese dopo la decisione. Simulazione:
  - `scripts/simulate_requests.py` invia all'API le "richieste future" tenute da parte;
  - `scripts/publish_outcomes.py` carica gli esiti reali in `s3://<raw>/outcomes/date=YYYY-MM-DD/` con lo stesso `request_id`;
  - un job schedulato unisce richieste catturate ed esiti e calcola AUC, Brier, costo ed equità sulla finestra. Pubblica le metriche su CloudWatch con un allarme quando scendono sotto le soglie del quality gate.
- Allarmi CloudWatch su latenza, 5xx dell'endpoint e dell'API, drift e qualità del modello → SNS.

**Documentazione (facoltativo ma consigliato)**
- **Model card** generata dalla pipeline (SageMaker Model Cards, o un Markdown su S3 se non disponibili): uso previsto, dati, metriche, equità, limiti noti, versione.

## Struttura (indicativa)
```
src/          train.py, inference.py, schema.py, monitoring.py, lambda/handler.py
pipeline/     build_pipeline.py (definizioni SDK) + steps/ (preprocess, evaluate, quality, drift)
terraform/    infrastruttura del problema; envs/ = configurazione dev/prod
scripts/      avvio pipeline, gestione registry, shadow test, simulazione richieste ed esiti
tests/        test locali (nessuna risorsa AWS)
```

A lavoro finito, come per la linear regression: diagramma dell'architettura, comandi di deploy/test/destroy, stima dei costi, tabella degli scostamenti dai requisiti con il motivo.
