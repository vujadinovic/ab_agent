# Ucitavanje CSV fajla (1. deo)
import re
import unicodedata
from pathlib import Path

import pandas as pd

# Najveca dozvoljena duzina imena kolone i vrednosti koje ce model videti.
MAX_NAME_LEN = 64
MAX_VALUE_LEN = 40
# Vrednosti cistimo samo u kolonama sa malo razlicitih vrednosti (npr. grupe).
MAX_DISTINCT_VALUES = 20


def _normalize(text):
    """Kontrolne znakove zameni razmakom, spoji vise razmaka u jedan, skini razmake sa krajeva."""
    cleaned = ""
    for ch in str(text):
        if unicodedata.category(ch).startswith("C"):
            cleaned += " "
        else:
            cleaned += ch
    return re.sub(r"\s+", " ", cleaned).strip()


def _shorten(text, max_len):
    """Ako je tekst predugacak, skrati ga i dodaj "…" na kraj."""
    if len(text) > max_len:
        return text[: max_len - 1] + "…"
    return text


def sanitize_text(text, max_len):
    """Ocisti tekst koji dolazi iz korisnikovog fajla."""
    return _shorten(_normalize(text), max_len)


def _unique_short_name(full, max_len, used):
    """Skrati `full`, ali tako da se ne poklopi ni sa jednim imenom iz `used`.

    Bez ovoga bi dve razlicite duge vrednosti posle skracivanja postale iste,
    pa bi se dve grupe (ili dve kolone) spojile u jednu.
    """
    name = _shorten(full, max_len)
    number = 2
    while name in used:
        suffix = f"_{number}"
        name = _shorten(full, max_len - len(suffix)) + suffix
        number += 1
    used.add(name)
    return name


def _clean_column_names(columns):
    """Imena kolona moraju ostati jedinstvena, cak i ako se razlikuju samo u razmacima."""
    used = set()
    return [_unique_short_name(_normalize(col), MAX_NAME_LEN, used) for col in columns]


def _clean_values(series):
    """Ocisti vrednosti jedne kolone. Prazna polja ostaju prazna.

    Vrednosti koje se razlikuju samo u razmacima ("control" i "  control ")
    namerno postaju iste. Vrednosti koje se razlikuju u sadrzaju ostaju razlicite
    i posle skracivanja.
    """
    full_for_value = {value: _normalize(value) for value in series.dropna().unique()}
    used = set()
    short_for_full = {
        full: _unique_short_name(full, MAX_VALUE_LEN, used)
        for full in dict.fromkeys(full_for_value.values())   # jedinstvene, istim redom
    }
    return series.map(lambda value: value if pd.isna(value) else short_for_full[full_for_value[value]])


def load_csv(path):
    """Procita CSV fajl, ocisti imena i oznake, i vrati tabelu (DataFrame)."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Fajl ne postoji: {path}")

    df = pd.read_csv(path)

    if len(df) == 0:
        raise ValueError("Fajl nema nijedan red.")

    df.columns = _clean_column_names(df.columns)

    # Ocisti tekstualne vrednosti, ali samo u kolonama sa malo razlicitih vrednosti.
    for col in df.columns:
        is_text = pd.api.types.is_string_dtype(df[col])
        few_values = df[col].nunique() <= MAX_DISTINCT_VALUES
        if is_text and few_values:
            df[col] = _clean_values(df[col])

    return df