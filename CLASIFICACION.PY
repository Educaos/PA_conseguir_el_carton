# -*- coding: utf-8 -*-
"""
=============================================================================
SCREENING BIBLIOGRÁFICO - REVISIÓN SISTEMÁTICA CON METAANÁLISIS
Tema: Bioadsorbentes frente a antibióticos y hormonas en medios acuosos
=============================================================================
"""

import os
import re
import unicodedata
import warnings

import rispy
import pandas as pd
import numpy as np
import pycountry
from rapidfuzz import fuzz
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 0. CONFIGURACIÓN ← EDITA AQUÍ
# ─────────────────────────────────────────────────────────────────────────────
RIS_FILE    = "tu_archivo.ris"   # ← Pon exactamente el nombre de tu archivo RIS aquí
OUTPUT_DIR  = "output"           
YEAR_MIN    = 2020               # Cambia a 2019 si prefieres incluir ese año en el rango
YEAR_MAX    = 2025
SIM_THRESHOLD = 95               

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 65)
print("  SCREENING BIBLIOGRÁFICO — BIOADSORBENTES / CONTAMINANTES EMERGENTES")
print("=" * 65)

# ─────────────────────────────────────────────────────────────────────────────
# 1. FUNCIÓN ÚNICA DE NORMALIZACIÓN DE TEXTO
# ─────────────────────────────────────────────────────────────────────────────
def normalizar(x) -> str:
    """Convierte cualquier valor a texto minúsculo sin tildes ni espacios extras."""
    if pd.isna(x) or x is None:
        return ""
    if isinstance(x, list):
        x = " ".join(str(i) for i in x if pd.notna(i))
    x = str(x)
    x = unicodedata.normalize("NFKD", x)
    x = "".join(c for c in x if not unicodedata.combining(c))
    x = x.lower().strip()
    x = re.sub(r"\s+", " ", x)
    return x

# ─────────────────────────────────────────────────────────────────────────────
# 2. CARGAR ARCHIVO RIS
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[1/7] Cargando archivo RIS: {RIS_FILE}")

with open(RIS_FILE, "r", encoding="utf-8", errors="ignore") as f:
    registros = rispy.load(f)

df = pd.DataFrame(registros)
total_cargados = len(df)
print(f"      Registros cargados: {total_cargados:,}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. NORMALIZAR COLUMNAS CLAVE
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2/7] Normalizando columnas...")

def get_col(df, *nombres, default=""):
    for n in nombres:
        if n in df.columns:
            return df[n].fillna(default)
    return pd.Series([default] * len(df), index=df.index)

df["title_raw"]   = get_col(df, "title", "primary_title")
df["abstract_raw"]= get_col(df, "abstract", "notes")
df["journal_raw"] = get_col(df, "journal_name", "journal", "secondary_title")
df["doi_raw"]     = get_col(df, "doi")
df["authors_raw"] = get_col(df, "authors", "author")

def primer_autor(x):
    if isinstance(x, list) and len(x) > 0:
        return normalizar(x[0])
    return normalizar(x)

df["autor1"] = df["authors_raw"].apply(primer_autor)

def extraer_anio(fila):
    for campo in ["year", "publication_year", "date", "py"]:
        if campo in fila.index and pd.notna(fila[campo]):
            m = re.search(r"(19|20)\d{2}", str(fila[campo]))
            if m:
                return int(m.group())
    return None

df["year"] = df.apply(extraer_anio, axis=1)

df["texto_busqueda"] = (df["title_raw"].apply(normalizar) + " " + df["abstract_raw"].apply(normalizar)).str.strip()
df["doi_norm"] = df["doi_raw"].apply(normalizar)

# ─────────────────────────────────────────────────────────────────────────────
# 4. DEDUPLICACIÓN
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/7] Detectando duplicados...")

# Por DOI exacto
tiene_doi = df["doi_norm"].str.len() > 0
df["dup_doi"] = False
df.loc[tiene_doi, "dup_doi"] = df.loc[tiene_doi].duplicated(subset=["doi_norm"], keep="first")
n_dup_doi = df["dup_doi"].sum()

# Por título similar (fuzzy)
candidatos = df[~df["dup_doi"]].copy()
candidatos["year_bucket"] = candidatos["year"].fillna(-1).astype(int)

df["dup_fuzzy"] = False
indices_mantener = set()
visitados = set()
por_anio = {}

for idx in candidatos.index:
    y = int(candidatos.loc[idx, "year_bucket"])
    por_anio.setdefault(y, []).append(idx)

for anio, indices in tqdm(por_anio.items(), desc="      Analizando similitud de títulos"):
    pool = []
    for yn in [anio - 1, anio, anio + 1]:
        pool.extend(por_anio.get(yn, []))
    for i in indices:
        if i in visitados:
            continue
        visitados.add(i)
        indices_mantener.add(i)
        titulo_i = candidatos.loc[i, "texto_busqueda"]
        if not titulo_i:
            continue
        for j in pool:
            if j == i or j in visitados:
                continue
            titulo_j = candidatos.loc[j, "texto_busqueda"]
            if not titulo_j:
                continue
            if fuzz.token_set_ratio(titulo_i, titulo_j) >= SIM_THRESHOLD:
                visitados.add(j)

df.loc[list(set(candidatos.index) - indices_mantener), "dup_fuzzy"] = True
n_dup_fuzzy = df["dup_fuzzy"].sum()

df_sin_dup = df[~(df["dup_doi"] | df["dup_fuzzy"])].copy()
print(f"      Registros únicos para screening: {len(df_sin_dup):,}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. KEYWORDS Y EXPRESIONES REGULARES
# ─────────────────────────────────────────────────────────────────────────────
KW_OBJETIVO = ["antibiotic", "antibiotics", "antibiotico", "pharmaceutical", "emerging contaminant", "micropollutant", "fluoroquinolone", "sulfonamide", "macrolide", "tetracycline", "ciprofloxacin", "amoxicillin", "hormone", "estrogen", "progesterone", "endocrine disruptor"]
KW_AGUA = ["water", "wastewater", "agua", "efluente", "aqueous", "sewage", "wwtp", "tratamiento de aguas"]
KW_ADSORCION = ["adsorption", "adsorbent", "adsorcion", "removal", "remocion", "biochar", "activated carbon", "mof", "nanocomposite", "biopolymer", "chitosan", "zeolite", "qmax", "qe", "mg/g", "isotherm", "kinetic", "langmuir", "freundlich"]
KW_EXCLUIR_CONTAM = ["pfas", "pesticide", "herbicide", "heavy metal", "microplastic", "oil spill", "dye", "methylene blue"]
KW_EXCLUIR_ESTUDIO = ["sensor", "biosensor", "drug delivery", "in vivo", "qpcr", "sars-cov-2", "advanced oxidation", "membrane filtration"]
KW_EXCLUIR_DOC = ["conference", "editorial", "letter", "erratum", "patent", "preprint"]

def compilar_regex(lista_kw):
    patron = r"(" + "|".join([re.escape(normalizar(k)) for k in lista_kw]) + r")"
    return re.compile(patron, re.IGNORECASE)

RX_OBJETIVO = compilar_regex(KW_OBJETIVO)
RX_AGUA = compilar_regex(KW_AGUA)
RX_ADSORCION = compilar_regex(KW_ADSORCION)
RX_EXC_C = compilar_regex(KW_EXCLUIR_CONTAM)
RX_EXC_E = compilar_regex(KW_EXCLUIR_ESTUDIO)
RX_EXC_D = compilar_regex(KW_EXCLUIR_DOC)

# ─────────────────────────────────────────────────────────────────────────────
# 6. SCORING Y CLASIFICACIÓN (FLUJO LINEAL)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4/7] Calculando scores y clasificando artículos...")

df_sin_dup["hits_objetivo"]  = df_sin_dup["texto_busqueda"].apply(lambda t: len(RX_OBJETIVO.findall(t)))
df_sin_dup["hits_agua"]      = df_sin_dup["texto_busqueda"].apply(lambda t: len(RX_AGUA.findall(t)))
df_sin_dup["hits_adsorcion"] = df_sin_dup["texto_busqueda"].apply(lambda t: len(RX_ADSORCION.findall(t)))

df_sin_dup["exc_contam"]  = df_sin_dup["texto_busqueda"].apply(lambda t: 1 if RX_EXC_C.search(t) else 0)
df_sin_dup["exc_estudio"] = df_sin_dup["texto_busqueda"].apply(lambda t: 1 if RX_EXC_E.search(t) else 0)
df_sin_dup["exc_doc"]     = df_sin_dup["texto_busqueda"].apply(lambda t: 1 if RX_EXC_D.search(t) else 0)

df_sin_dup["anio_valido"] = df_sin_dup["year"].between(YEAR_MIN, YEAR_MAX, inclusive="both").fillna(False)

df_sin_dup["score"] = (df_sin_dup["hits_objetivo"] * 4 + df_sin_dup["hits_agua"] * 2 + df_sin_dup["hits_adsorcion"] * 3 - df_sin_dup["exc_contam"] * 8 - df_sin_dup["exc_estudio"] * 6 - df_sin_dup["exc_doc"] * 6)

df_sin_dup["pasa_regla_core"] = ((df_sin_dup["hits_objetivo"] > 0) & (df_sin_dup["hits_agua"] > 0) & (df_sin_dup["hits_adsorcion"] > 0) & (df_sin_dup["anio_valido"] == True))

def etiquetar(fila):
    if fila["exc_doc"] or fila["exc_contam"] or not fila["anio_valido"]: return "EXCLUIDO"
    if fila["exc_estudio"] and fila["score"] <= 2: return "EXCLUIDO"
    if fila["pasa_regla_core"] and fila["score"] >= 12: return "INCLUIDO_ALTA"
    if fila["pasa_regla_core"] and fila["score"] >= 7: return "INCLUIDO_MEDIA"
    if fila["score"] >= 3: return "PRIORIDAD_BAJA"
    return "EXCLUIDO"

df_sin_dup["etiqueta"] = df_sin_dup.apply(etiquetar, axis=1)

# ─────────────────────────────────────────────────────────────────────────────
# 7. EXTRACCIÓN DE DATOS CUANTITATIVOS
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5/7] Extrayendo datos cuantitativos...")

df_sin_dup["qmax_mg_g"] = df_sin_dup["texto_busqueda"].apply(lambda t: float(m.group(1)) if (m := re.search(r"qmax[^0-9]{0,10}([\d]+\.?[\d]*)", t)) else None)
df_sin_dup["remocion_pct"] = df_sin_dup["texto_busqueda"].apply(lambda t: float(m.group(1)) if (m := re.search(r"([\d]{1,3}\.?[\d]*)\s*%\s*(removal|remocion|eliminacion)", t)) else None)
df_sin_dup["tiene_cuant"] = df_sin_dup["texto_busqueda"].apply(lambda t: any(re.search(p, t) for p in [r"\bqmax\b", r"\bqe\b", r"\bmg\s*/\s*g\b", r"%\s*removal", r"langmuir"]))

# ─────────────────────────────────────────────────────────────────────────────
# 8. DETECCIÓN DE PAÍS Y ADSORBENTE
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6/7] Detectando país y tipo de adsorbente...")

lista_paises = list(set([normalizar(c.name) for c in pycountry.countries]))

def detectar_pais(texto):
    if not texto: return None
    texto = normalizar(texto).replace("usa", "united states").replace("uk", "united kingdom")
    encontrados = [p for p in lista_paises if re.search(r"\b" + re.escape(p) + r"\b", texto)]
    return encontrados[-1] if encontrados else None

df_sin_dup["texto_afil"] = df_sin_dup.apply(lambda fila: " | ".join([str(fila[c]) for c in ["affiliations", "addresses", "journal_raw"] if c in fila.index and pd.notna(fila[c])]), axis=1)
df_sin_dup["pais"] = df_sin_dup["texto_afil"].apply(detectar_pais)

# ─────────────────────────────────────────────────────────────────────────────
# 9. EXPORTAR LOS CSVs
# ─────────────────────────────────────────────────────────────────────────────
print("\n[7/7] Exportando CSVs...")

df_incluidos = df_sin_dup[df_sin_dup["etiqueta"].isin(["INCLUIDO_ALTA", "INCLUIDO_MEDIA"])].copy()

df_sin_dup.to_csv(os.path.join(OUTPUT_DIR, "01_todos_los_articulos.csv"), index=False, encoding="utf-8-sig")
df_incluidos.to_csv(os.path.join(OUTPUT_DIR, "03_bibliometrico.csv"), index=False, encoding="utf-8-sig")
df_incluidos[df_incluidos["tiene_cuant"] == True].to_csv(os.path.join(OUTPUT_DIR, "04_datos_cuantitativos.csv"), index=False, encoding="utf-8-sig")

print("\n" + "=" * 65)
print("  PROCESO FINALIZADO CON ÉXITO")
print("=" * 65)
print(f"  Total cargados: {total_cargados:,} | Incluidos (Alta+Media): {len(df_incluidos):,}")
print("  Tus archivos CSV están listos en la carpeta 'output/'")