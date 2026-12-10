"""Costanti dei dati di P1 (insolvenza carte di credito), condivise dai notebook e dalla produzione.

Caricamento e split si fanno direttamente con pandas e scikit-learn nei notebook:

    raw = pd.read_parquet(RAW_PATH)                               # colonne originali ID, X1…X23, Y
    df = raw.rename(columns=COLUMN_NAMES).set_index("ID")
    train_val, test = train_test_split(df, test_size=0.15, stratify=df[TARGET], random_state=SEED)
    train, val = train_test_split(train_val, test_size=0.15 / 0.85, stratify=train_val[TARGET], random_state=SEED)
"""

from __future__ import annotations

from .pipeline import INPUT_FIELDS, TARGET

UCI_ID = 350
SEED = 42

# ucimlrepo restituisce X1…X23 e Y: nomi originali del dataset (README UCI).
COLUMN_NAMES = {f"X{i}": name for i, name in enumerate(INPUT_FIELDS, start=1)}
COLUMN_NAMES["Y"] = TARGET
