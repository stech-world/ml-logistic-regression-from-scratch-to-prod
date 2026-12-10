"""Pipeline di P1 (insolvenza carte di credito), condivisa tra notebook e produzione.

Input: un DataFrame con le colonne `INPUT_FIELDS` (i campi che l'app invia al momento
della richiesta di aumento del fido). Output: la probabilità di insolvenza nel mese successivo.

    campi grezzi ──► add_features ──► ColumnTransformer ──► StandardScaler ──► LogisticRegression ("clf")
                     (stato PAY_0,      (imputazione,         (tutte le colonne,
                      storico ritardi,   one-hot)              anche le one-hot)
                      log importi,
                      utilizzo fido)

Lo `StandardScaler` finale standardizza **tutte** le colonne, comprese le one-hot: così
ogni coefficiente si legge "per una deviazione standard" (confrontabili tra loro) e il
contributo `coef × valore_standardizzato` di `explain.py` è esattamente il valore SHAP.

Il preprocessing restituisce un DataFrame (`set_output(transform="pandas")`): i nomi delle colonne
arrivano al classificatore, quindi i coefficienti si leggono in modo nativo con
`pipeline["clf"].coef_[0]` e `pipeline["clf"].feature_names_in_`.

La pipeline completa si compone nei notebook con scikit-learn:

    Pipeline([("prep", build_preprocessor()), ("clf", LogisticRegression(C=..., max_iter=2000))])

Il nome `"clf"` è usato da `explain.py` e da `GridSearchCV` (`clf__C`).

Compatibile con scikit-learn 1.4 (container SageMaker): nessuna API più recente.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "default"  # 1 = insolvente il mese successivo

PAY_STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]  # PAY_0 = mese più recente
BILL_AMTS = [f"BILL_AMT{k}" for k in range(1, 7)]                    # 1 = mese più recente
PAY_AMTS = [f"PAY_AMT{k}" for k in range(1, 7)]

# Campi della richiesta (schema API): tutto ciò che è noto al momento della richiesta.
INPUT_FIELDS = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", *PAY_STATUS, *BILL_AMTS, *PAY_AMTS]

PROTECTED = ("SEX", "AGE")

# Schema di input: tipo intero per tutti i campi; range validi e codici ammessi (01_eda §9).
# I codici non documentati di EDUCATION (0, 5, 6) e MARRIAGE (0) sono ammessi perché
# compaiono nei dati: `add_features` li raggruppa in "other".
INPUT_SCHEMA: dict[str, dict] = {
    "LIMIT_BAL": {"min": 1, "max": 10_000_000},
    "SEX": {"allowed": [1, 2]},
    "EDUCATION": {"allowed": [0, 1, 2, 3, 4, 5, 6]},
    "MARRIAGE": {"allowed": [0, 1, 2, 3]},
    "AGE": {"min": 18, "max": 100},
    **{c: {"allowed": list(range(-2, 9))} for c in PAY_STATUS},
    **{c: {"min": -10_000_000, "max": 10_000_000} for c in BILL_AMTS},
    **{c: {"min": 0, "max": 10_000_000} for c in PAY_AMTS},
}

# Etichette leggibili dei codici categorici (README UCI + raggruppamenti di 01_eda §5).
SEX_LABELS = {1: "male", 2: "female"}
EDUCATION_LABELS = {1: "graduate_school", 2: "university", 3: "high_school", 4: "other", 0: "other", 5: "other", 6: "other"}
MARRIAGE_LABELS = {1: "married", 2: "single", 3: "other", 0: "other"}

# Stato dell'ultimo estratto conto (PAY_0): la prima modalità è il riferimento (droppata).
# Nomi neutri di proposito (01_eda §6): la documentazione UCI definisce solo −1 ("pay duly")
# e 1…9 (mesi di ritardo); 0 e −2 non sono documentati, e le letture diffuse ("revolving",
# "nessun utilizzo") non reggono del tutto il confronto con i saldi.
PAY_0_CATEGORIES = ["code_0", "code_-2", "pay_duly", "late_1", "late_2", "late_3+"]

# Feature in ingresso al ColumnTransformer (prodotte da add_features).
NUMERIC_FEATURES = [
    "log_limit_bal",       # log(LIMIT_BAL): il limite ha una coda lunga
    "max_delay_past",      # ritardo massimo (mesi) in PAY_2…PAY_6
    "n_late_past",         # quanti dei 5 mesi precedenti sono in ritardo
    "utilization",         # BILL_AMT1 / LIMIT_BAL, tagliato in [-0.5, 1.5]
    # Niente log(BILL_AMT1): +0.001 di AUC, ma collineare con `utilization` e con segno
    # opposto, darebbe motivazioni assurde ("saldo basso" → rifiuto). 01_eda §10.
    "log_pay_amt1",        # log1p dei pagamenti degli ultimi tre mesi
    "log_pay_amt2",
    "log_pay_amt3",
]
CATEGORICAL_FEATURES = ["PAY_0_status", "EDUCATION", "MARRIAGE"]
CATEGORIES = {
    "PAY_0_status": PAY_0_CATEGORIES,
    "EDUCATION": ["graduate_school", "university", "high_school", "other"],
    "MARRIAGE": ["married", "single", "other"],
    "SEX": ["male", "female"],
}


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Feature derivate dai campi grezzi. Funzione pura: stessa logica in training e in produzione."""
    out = pd.DataFrame(index=X.index)
    past = X[PAY_STATUS[1:]].clip(lower=0)  # -2, -1, 0 → nessun ritardo

    out["log_limit_bal"] = np.log(X["LIMIT_BAL"].clip(lower=1))
    out["max_delay_past"] = past.max(axis=1)
    out["n_late_past"] = (past >= 1).sum(axis=1)
    out["utilization"] = (X["BILL_AMT1"] / X["LIMIT_BAL"].clip(lower=1)).clip(-0.5, 1.5)
    for k in (1, 2, 3):
        out[f"log_pay_amt{k}"] = np.log1p(X[f"PAY_AMT{k}"].clip(lower=0))

    pay_0 = X["PAY_0"]
    out["PAY_0_status"] = np.select(
        [pay_0 == -2, pay_0 == -1, pay_0 == 1, pay_0 == 2, pay_0 >= 3],
        ["code_-2", "pay_duly", "late_1", "late_2", "late_3+"],
        default="code_0",
    ).astype(object)
    out["EDUCATION"] = X["EDUCATION"].map(EDUCATION_LABELS)
    out["MARRIAGE"] = X["MARRIAGE"].map(MARRIAGE_LABELS)

    # Attributi protetti: passati sempre, usati solo se la pipeline li include.
    out["SEX"] = X["SEX"].map(SEX_LABELS)
    out["AGE"] = X["AGE"].astype(float)
    return out


def build_preprocessor(protected: tuple[str, ...] = ()) -> Pipeline:
    """Preprocessing del modello: unico in training, nei notebook (anche con gli attributi protetti) e in produzione."""
    unknown = set(protected) - set(PROTECTED)
    if unknown:
        raise ValueError(f"attributi protetti non previsti: {unknown}")
    numeric = NUMERIC_FEATURES + (["AGE"] if "AGE" in protected else [])
    categorical = CATEGORICAL_FEATURES + (["SEX"] if "SEX" in protected else [])
    numeric_steps = Pipeline([("impute", SimpleImputer(strategy="median"))])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            categories=[CATEGORIES[c] for c in categorical],
            # Toglie la prima modalità (riferimento): senza, one-hot + intercetta sono
            # collineari e senza regolarizzazione i coefficienti non sono identificabili.
            drop="first",
            handle_unknown="ignore",  # modalità ignota → tutte zero = riferimento
            sparse_output=False,
        )),
    ])
    columns = ColumnTransformer(
        [("num", numeric_steps, numeric), ("cat", categorical_steps, categorical)],
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("columns", columns),
        ("scale", StandardScaler()),
    ]).set_output(transform="pandas")


def validate_input(X: pd.DataFrame) -> list[str]:
    """Controlla `X` contro `INPUT_SCHEMA`. Restituisce la lista degli errori (vuota se valido)."""
    errors = []
    missing = [c for c in INPUT_FIELDS if c not in X.columns]
    if missing:
        return [f"campi mancanti: {missing}"]
    for col, rule in INPUT_SCHEMA.items():
        s = X[col]
        if s.isna().any():
            errors.append(f"{col}: valori mancanti")
            continue
        if not pd.api.types.is_numeric_dtype(s) or not np.all(np.mod(s, 1) == 0):
            errors.append(f"{col}: atteso un intero")
            continue
        if "allowed" in rule and not s.isin(rule["allowed"]).all():
            errors.append(f"{col}: codici non ammessi {sorted(set(s) - set(rule['allowed']))}")
        if "min" in rule and (s < rule["min"]).any():
            errors.append(f"{col}: valori < {rule['min']}")
        if "max" in rule and (s > rule["max"]).any():
            errors.append(f"{col}: valori > {rule['max']}")
    return errors
