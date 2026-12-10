# 03 – Messa in produzione su AWS

Portare in produzione il modello scikit-learn della sezione 02 **come se fosse un task reale**. Valgono gli stessi requisiti comuni di [`linear-regression/03-production`](../../linear-regression/03-production/README.md) (Terraform, state remoto, bucket cifrati, SageMaker Pipelines, Model Registry, IAM least privilege, CloudWatch + SNS, budget, `terraform destroy` verificato). Qui ci sono solo le differenze.

## Cosa c'è di nuovo rispetto alla linear regression

| Tema | Linear regression | Logistic regression |
|---|---|---|
| Serving | real-time (p1), batch (p2) | real-time con **motivazioni** in ogni risposta |
| Condizione per registrare il modello | RMSE ≤ soglia | AUC, costo atteso **ed equità** devono passare tutti |
| Tracciamento esperimenti | metriche nel Model Registry | **MLflow gestito su SageMaker** |
| Rilascio di un nuovo modello | update dell'endpoint | **shadow test**: il nuovo modello riceve una copia del traffico reale prima della promozione |
| Monitoraggio | drift delle feature (PSI) | drift **e qualità del modello** quando arrivano le insolvenze reali (ground truth) |

## Nota sui servizi AWS

Dal 30/07/2026 **SageMaker Model Monitor e SageMaker Clarify non sono più aperti ai nuovi clienti** ([Model Monitor](https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor-availability-change.html), [Clarify](https://docs.aws.amazon.com/sagemaker/latest/dg/clarify-availability-change.html), [servizi in manutenzione](https://docs.aws.amazon.com/general/latest/gr/maintenance_services.html)). Quindi equità, spiegazioni e monitoraggio si implementano con codice proprio (`fairness.py`, `explain.py` della sezione 02), che è anche la scelta più didattica.

**Prima di iniziare**, verificare nella documentazione che siano ancora disponibili per nuovi clienti le funzionalità usate qui: MLflow gestito, shadow variants degli endpoint, Model Registry, Pipelines.

## Risorse condivise

Si riusano quelle della linear regression, senza duplicarle:
- **Bootstrap** (budget + bucket dello state): già applicato una volta per account. Si usa lo stesso bucket con chiavi diverse (`logreg-p1-credit-default/<env>/terraform.tfstate`).
- **Moduli** (`s3-bucket`, `sagemaker-role`, `sns-alerts`): referenziati con percorso relativo (`../../../../linear-regression/03-production/modules/...`). Se in futuro gli algoritmi che li usano diventano tre o più, spostarli in una cartella comune alla radice di `machine-learning/`.
- Il budget AWS è unico per l'account: verificare che la soglia basti anche per questo progetto.

## Problemi

| Cartella | Pattern |
|---|---|
| [`p1-credit-default`](p1-credit-default/) | decisione real-time con spiegazioni, controllo di equità, shadow test, monitoraggio con ground truth |
