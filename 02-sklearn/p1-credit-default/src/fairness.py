"""Metriche di equità, implementate a mano (nessuna libreria esterna).

Due punti di vista, da non confondere:
- **modello**: classe positiva = insolvente, predizione positiva = rifiuto.
  `tpr` = insolventi rifiutati, `fpr` = buoni pagatori rifiutati, `precision` = insolventi tra i rifiutati.
- **equità**: l'esito favorevole è l'**approvazione** e chi la "merita" è il buon pagatore.
  `good_approval_rate` = P(approvato | buon pagatore) = 1 − fpr: è il TPR dell'esito favorevole,
  quello che l'**equal opportunity** chiede uguale tra i gruppi.

Le etichette di gruppo si costruiscono con pandas, usando le costanti qui sotto:

    pd.cut(X["AGE"], bins=AGE_BINS, labels=AGE_LABELS)     # fasce d'età del README
    X["SEX"].map(SEX_LABELS)

Riusato nello step di evaluation della pipeline di produzione e nel monitoraggio.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

AGE_BINS = [0, 29, 50, 200]          # fasce del README: < 30, 30–50, > 50
AGE_LABELS = ["<30", "30-50", ">50"]
SEX_LABELS = {1: "uomo", 2: "donna"}
FOUR_FIFTHS = 0.8


def group_metrics(y_true, y_reject, groups) -> pd.DataFrame:
    """Per gruppo: numerosità, tasso di insolvenza, tasso di approvazione, TPR, FPR, precision."""
    df = pd.DataFrame({
        "y": np.asarray(y_true).astype(int),
        "reject": np.asarray(y_reject).astype(bool),
        "group": np.asarray(groups),
    })
    rows = {}
    for g, d in df.groupby("group", sort=True):
        pos, neg = d["y"] == 1, d["y"] == 0
        tp = int((d["reject"] & pos).sum())
        fp = int((d["reject"] & neg).sum())
        rows[g] = {
            "n": len(d),
            "default_rate": pos.mean(),
            "approval_rate": 1 - d["reject"].mean(),
            "tpr": tp / pos.sum() if pos.any() else np.nan,
            "fpr": fp / neg.sum() if neg.any() else np.nan,
            "precision": tp / (tp + fp) if tp + fp else np.nan,
            "good_approval_rate": 1 - fp / neg.sum() if neg.any() else np.nan,
        }
    return pd.DataFrame(rows).T.astype({"n": int})


def disparate_impact(metrics: pd.DataFrame) -> float:
    """Rapporto tra il tasso di approvazione più basso e il più alto (regola dei 4/5: ≥ 0.8)."""
    rates = metrics["approval_rate"]
    return float(rates.min() / rates.max()) if rates.max() > 0 else np.nan


def equal_opportunity_difference(metrics: pd.DataFrame) -> float:
    """Differenza massima tra i gruppi di P(approvato | buon pagatore). 0 = parità."""
    rates = metrics["good_approval_rate"]
    return float(rates.max() - rates.min())


def fairness_report(y_true, proba, threshold: float, groups: dict[str, pd.Series]) -> dict:
    """Metriche di equità per ogni attributo (`groups`: nome → etichetta di gruppo per riga)."""
    y_reject = np.asarray(proba) >= threshold
    report = {}
    for name, g in groups.items():
        m = group_metrics(y_true, y_reject, g)
        di = disparate_impact(m)
        report[name] = {
            "disparate_impact": di,
            "passes_four_fifths": bool(di >= FOUR_FIFTHS),
            "equal_opportunity_difference": equal_opportunity_difference(m),
            "groups": m.round(4).to_dict(orient="index"),
        }
    return report

