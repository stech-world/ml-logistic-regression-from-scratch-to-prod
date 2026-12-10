"""Motivazioni delle decisioni (reason codes) per la pipeline logistica di `pipeline.py`.

Per un modello lineare il log-odds è una somma:

    logit(p) = b + Σ_j coef_j · z_j          (z_j = feature standardizzata sul train)

Il contributo `coef_j · z_j` dice di quanto la feature j sposta il log-odds del cliente
rispetto al **cliente medio del train** (z = 0 per tutte le feature, perché lo scaler le
centra). Con feature indipendenti è esattamente il valore **SHAP** di un modello lineare,
`coef_j · (x_j − E[x_j])`: per questo `StandardScaler` è applicato anche alle one-hot.

Le colonne one-hot della stessa variabile (es. `EDUCATION_*`) vengono sommate: i valori
SHAP sono additivi, quindi il contributo di un gruppo è la somma dei suoi contributi.
Per lo stesso motivo i pagamenti dei tre mesi diventano un'unica motivazione
(`recent_payments`), invece di tre righe quasi uguali.
"""

from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline

from .pipeline import CATEGORIES, add_features

_STATUS_TEXT = {
    # Solo il significato documentato da UCI: per 0 e −2 si riporta il codice (01_eda §6).
    "code_-2": "stato dell'ultimo estratto conto: codice −2",
    "pay_duly": "stato dell'ultimo estratto conto: pagato regolarmente (codice −1)",
    "code_0": "stato dell'ultimo estratto conto: codice 0",
    "late_1": "ritardo di 1 mese sull'ultimo estratto conto",
    "late_2": "ritardo di 2 mesi sull'ultimo estratto conto",
    "late_3+": "ritardo di 3 o più mesi sull'ultimo estratto conto",
}
_EDUCATION_TEXT = {
    "graduate_school": "post-laurea",
    "university": "laurea",
    "high_school": "scuola superiore",
    "other": "altro",
}
_MARRIAGE_TEXT = {"married": "sposato/a", "single": "non sposato/a", "other": "altro"}
_SEX_TEXT = {"male": "uomo", "female": "donna"}


def _nt(x: float) -> str:
    return f"NT$ {x:,.0f}".replace(",", ".")


def _text(feature: str, raw: pd.Series, feat: pd.Series) -> str:
    """Frase leggibile per una feature, dal valore grezzo (`raw`) e derivato (`feat`) del cliente."""
    if feature == "PAY_0_status":
        return _STATUS_TEXT[feat["PAY_0_status"]]
    if feature == "max_delay_past":
        d = int(feat["max_delay_past"])
        return "nessun ritardo nei 5 mesi precedenti" if d == 0 else (
            f"ritardo massimo di {d} {'mese' if d == 1 else 'mesi'} nei 5 mesi precedenti"
        )
    if feature == "n_late_past":
        n = int(feat["n_late_past"])
        return f"{n} mesi su 5 in ritardo nello storico recente" if n != 1 else (
            "1 mese su 5 in ritardo nello storico recente"
        )
    if feature == "log_limit_bal":
        return f"limite di credito di {_nt(raw['LIMIT_BAL'])}"
    if feature == "utilization":
        return f"utilizzo del fido al {raw['BILL_AMT1'] / raw['LIMIT_BAL']:.0%} sull'ultimo estratto conto"
    if feature == "recent_payments":
        amounts = [raw[f"PAY_AMT{k}"] for k in (1, 2, 3)]
        if not any(amounts):
            return "nessun pagamento negli ultimi tre mesi"
        return "pagamenti bassi negli ultimi tre mesi (dal più recente: " + ", ".join(_nt(a) for a in amounts) + ")"
    if feature == "EDUCATION":
        return f"titolo di studio: {_EDUCATION_TEXT[feat['EDUCATION']]}"
    if feature == "MARRIAGE":
        return f"stato civile: {_MARRIAGE_TEXT[feat['MARRIAGE']]}"
    if feature == "SEX":
        return f"sesso: {_SEX_TEXT[feat['SEX']]}"
    if feature == "AGE":
        return f"età: {int(raw['AGE'])} anni"
    return feature


_REASON_GROUPS = {f"log_pay_amt{k}": "recent_payments" for k in (1, 2, 3)}


def _reason_group(column: str) -> str:
    """Motivazione a cui appartiene una colonna: 'EDUCATION_other' → 'EDUCATION', 'log_pay_amt2' → 'recent_payments'."""
    source = next((cat for cat in CATEGORIES if column.startswith(cat + "_")), column)
    return _REASON_GROUPS.get(source, source)


def contributions(pipeline: Pipeline, X: pd.DataFrame, group: bool = True) -> pd.DataFrame:
    """Contributi al log-odds di ogni feature per ogni cliente (`coef × valore standardizzato`).

    Con `group=True` le colonne one-hot sono sommate per variabile di origine e i tre
    pagamenti in `recent_payments`.
    Proprietà: `contributions(...).sum(axis=1) + intercept_ == logit(p)`. L'intercetta è il
    log-odds del "cliente medio del train" (z = 0), da cui i contributi partono.
    """
    Z = pipeline["prep"].transform(X)          # DataFrame: colonne standardizzate, con i nomi
    contrib = Z * pipeline["clf"].coef_[0]
    if group:
        contrib = contrib.T.groupby(_reason_group, sort=False).sum().T
    return contrib


def reason_codes(
    pipeline: Pipeline, X: pd.DataFrame, top_k: int = 3, min_contribution: float = 0.05
) -> list[list[dict]]:
    """Per ogni cliente, le `top_k` feature che spingono di più verso il rifiuto.

    Restituisce, per riga di `X`, una lista di `{"feature", "contribution", "text"}`
    ordinata per contributo decrescente. Solo contributi verso l'insolvenza e di almeno
    `min_contribution` sul log-odds (circa +5% sugli odds): sotto quella soglia una
    feature non è una motivazione credibile. Un cliente può quindi avere meno di `top_k`
    motivazioni.
    """
    contrib = contributions(pipeline, X)
    feats = add_features(X)
    out = []
    for idx in X.index:
        row = contrib.loc[idx]
        top = row[row >= min_contribution].sort_values(ascending=False).head(top_k)
        out.append([
            {
                "feature": feature,
                "contribution": round(float(value), 4),
                "text": _text(feature, X.loc[idx], feats.loc[idx]),
            }
            for feature, value in top.items()
        ])
    return out
