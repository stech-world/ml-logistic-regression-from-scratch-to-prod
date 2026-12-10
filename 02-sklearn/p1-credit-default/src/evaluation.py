"""Costo degli errori: l'unica metrica di business che scikit-learn non ha.

Convenzione: classe positiva = insolvente (1). Predire 1 vuol dire **rifiutare** la richiesta.
- falso negativo (FN): fido concesso a chi diventa insolvente → costo `COST_FN`;
- falso positivo (FP): cliente buono rifiutato, margine perso → costo `COST_FP`.

Le altre metriche (ROC-AUC, log-loss, precision…) si usano direttamente da `sklearn.metrics`.
Riusato nello step di evaluation della pipeline di produzione (quality gate).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix

COST_FN = 5.0
COST_FP = 1.0


def expected_cost(y_true, y_reject, cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> float:
    """Costo medio per richiesta, `(cost_fn·FN + cost_fp·FP) / n`, in unità di "un cliente buono perso"."""
    tn, fp, fn, tp = confusion_matrix(y_true, np.asarray(y_reject).astype(int), labels=[0, 1]).ravel()
    return float((cost_fn * fn + cost_fp * fp) / (tn + fp + fn + tp))
