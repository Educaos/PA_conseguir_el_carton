# -*- coding: utf-8 -*-
"""
=============================================================================
SCREENING BIBLIOGRÁFICO - REVISIÓN SISTEMÁTICA CON METAANÁLISIS
Tema: Bioadsorbentes frente a antibióticos y hormonas en medios acuosos
=============================================================================

CÓMO USAR EN VS CODE:
  1. Instalar dependencias:
       pip install rispy pandas numpy rapidfuzz unidecode tqdm pycountry

  2. Poner tu archivo .ris en la misma carpeta que este script
     y escribir su nombre en la variable RIS_FILE (línea ~40)

  3. Ejecutar:
       python screening_meta_analysis.py

  OUTPUTS GENERADOS (en carpeta "output/"):
    - 01_todos_los_articulos.csv         → Todos los registros con su etiqueta y razón
    - 02_prisma_flujo.csv                → Conteos para diagrama PRISMA
    - 03_bibliometrico.csv               → Año, país, revista, adsorbente (incluidos)
    - 04_datos_cuantitativos.csv         → qmax, % remoción, isoterma, cinética (incluidos)

=============================================================================
CRITERIOS APLICADOS
  Inclusión : 2020–2025, revistas indexadas, antibióticos/hormonas,
              bioadsorbentes, datos cuantitativos, medio acuoso.
  Exclusión : fuera de rango, contaminantes distintos (pesticidas, metales,
              colorantes, PFAS), estudios biomédicos/sensores/genética,
              actas de conferencia, erratas, patentes.
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0. CONFIGURACIÓN  ← EDITA AQUÍ
# ─────────────────────────────────────────────────────────────────────────────
import os

RIS_FILE    = "F_biblio_zotero_29131_afterclean.ris"   # ← nombre de tu archivo RIS
OUTPUT_DIR  = "output"           # carpeta donde se guardarán los CSVs
YEAR_MIN    = 2020
YEAR_MAX    = 2025
SIM_THRESHOLD = 95               # umbral fuzzy (95 = estricto, menos falsos positivos)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. LIBRERÍAS
# ─────────────────────────────────────────────────────────────────────────────
import re
import unicodedata
import warnings

import rispy
import pandas as pd
import numpy as np
import pycountry
from rapidfuzz import fuzz
from tqdm import tqdm
from unidecode import unidecode

warnings.filterwarnings("ignore")

print("=" * 65)
print("  SCREENING BIBLIOGRÁFICO — BIOADSORBENTES / CONTAMINANTES EMERGENTES")
print("=" * 65)

# ─────────────────────────────────────────────────────────────────────────────
# 2. FUNCIÓN ÚNICA DE NORMALIZACIÓN DE TEXTO
#    (una sola versión para todo el script)
# ─────────────────────────────────────────────────────────────────────────────
def normalizar(x) -> str:
    """Convierte cualquier valor a texto minúsculo sin tildes ni espacios extras."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if isinstance(x, list):
        x = " ".join(str(i) for i in x if i is not None)
    x = str(x)
    x = unicodedata.normalize("NFKD", x)
    x = "".join(c for c in x if not unicodedata.combining(c))
    x = x.lower().strip()
    x = re.sub(r"\s+", " ", x)
    return x

# ─────────────────────────────────────────────────────────────────────────────
# 3. CARGAR ARCHIVO RIS
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[1/7] Cargando archivo RIS: {RIS_FILE}")

with open(RIS_FILE, "r", encoding="utf-8", errors="ignore") as f:
    registros = rispy.load(f)

df = pd.DataFrame(registros)
total_cargados = len(df)
print(f"      Registros cargados: {total_cargados:,}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. NORMALIZAR COLUMNAS CLAVE
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2/7] Normalizando columnas...")

def get_col(df, *nombres, default=""):
    """Obtiene la primera columna que exista en el dataframe."""
    for n in nombres:
        if n in df.columns:
            return df[n].fillna(default)
    return pd.Series([default] * len(df), index=df.index)

# Columnas raw (texto original, para exportar legible)
df["title_raw"]   = get_col(df, "title", "primary_title")
df["abstract_raw"]= get_col(df, "abstract", "notes")
df["journal_raw"] = get_col(df, "journal_name", "journal", "secondary_title")
df["doi_raw"]     = get_col(df, "doi")
df["authors_raw"] = get_col(df, "authors", "author")

# Primer autor
def primer_autor(x):
    if isinstance(x, list) and len(x) > 0:
        return normalizar(x[0])
    return normalizar(x)

df["autor1"] = df["authors_raw"].apply(primer_autor)

# Año (busca en múltiples campos posibles)
def extraer_anio(fila):
    for campo in ["year", "publication_year", "date", "py"]:
        if campo in fila.index and pd.notna(fila[campo]):
            m = re.search(r"(19|20)\d{2}", str(fila[campo]))
            if m:
                return int(m.group())
    return None

df["year"] = df.apply(extraer_anio, axis=1)

# Texto combinado para búsqueda de keywords (normalizado)
df["texto_busqueda"] = (
    df["title_raw"].apply(normalizar) + " " +
    df["abstract_raw"].apply(normalizar)
).str.strip()

# DOI normalizado (para deduplicación)
df["doi_norm"] = df["doi_raw"].apply(normalizar)

print(f"      Columnas normalizadas. Ejemplo de título: {df['title_raw'].iloc[0][:80]}...")

# ─────────────────────────────────────────────────────────────────────────────
# 5. DEDUPLICACIÓN
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/7] Detectando duplicados...")

# 5A. Por DOI exacto
tiene_doi = df["doi_norm"].str.len() > 0
df["dup_doi"] = False
df.loc[tiene_doi, "dup_doi"] = df.loc[tiene_doi].duplicated(subset=["doi_norm"], keep="first")

n_dup_doi = df["dup_doi"].sum()
print(f"      Duplicados por DOI: {n_dup_doi:,}")

# 5B. Por título similar (fuzzy) — solo en los que no son duplicados por DOI
candidatos = df[~df["dup_doi"]].copy()
candidatos["year_bucket"] = candidatos["year"].fillna(-1).astype(int)

df["dup_fuzzy"] = False
indices_mantener = set()
visitados = set()

por_anio = {}
for idx in candidatos.index:
    y = int(candidatos.loc[idx, "year_bucket"])
    por_anio.setdefault(y, []).append(idx)

for anio, indices in tqdm(por_anio.items(), desc="      Fuzzy dedup"):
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

duplicados_fuzzy = list(set(candidatos.index) - indices_mantener)
df.loc[duplicados_fuzzy, "dup_fuzzy"] = True
n_dup_fuzzy = df["dup_fuzzy"].sum()
print(f"      Duplicados por título (fuzzy): {n_dup_fuzzy:,}")

total_duplicados = n_dup_doi + n_dup_fuzzy
df_sin_dup = df[~(df["dup_doi"] | df["dup_fuzzy"])].copy()
print(f"      Registros después de deduplicación: {len(df_sin_dup):,}")

# ─────────────────────────────────────────────────────────────────────────────
# 6. KEYWORDS / CRITERIOS DE INCLUSIÓN Y EXCLUSIÓN
# ─────────────────────────────────────────────────────────────────────────────

# ── A) Contaminantes objetivo (antibióticos + hormonas) ─────────────────────
KW_OBJETIVO = [
    # generales
    "antibiotic", "antibiotics", "antibiotico", "antibioticos",
    "pharmaceutical", "pharmaceuticals", "farmaceutico",
    "emerging contaminant", "emerging contaminants",
    "contaminante emergente", "contaminantes emergentes",
    "micropollutant", "micropollutants", "micropoluente",
    # clases de antibióticos
    "fluoroquinolone", "fluoroquinolones", "quinolone", "quinolones",
    "sulfonamide", "sulfonamides", "macrolide", "macrolides",
    "beta-lactam", "betalactam", "cephalosporin", "cephalosporins",
    "tetracycline", "oxytetracycline", "chlortetracycline", "doxycycline",
    "tetraciclina", "oxitetraciclina", "clortetraciclina", "doxiciclina",
    "ciprofloxacin", "norfloxacin", "ofloxacin", "levofloxacin",
    "ciprofloxacino", "norfloxacino", "ofloxacino",
    "sulfamethoxazole", "trimethoprim", "sulfametoxazol",
    "amoxicillin", "ampicillin", "amoxicilina", "ampicilina",
    "chloramphenicol", "cloranfenicol",
    "erythromycin", "azithromycin", "clarithromycin",
    "eritromicina", "azitromicina", "claritromicina",
    # hormonas / disruptores endocrinos
    "hormone", "hormones", "hormona", "hormonas", "hormonio",
    "estrogen", "estrogens", "estrogeno", "estrona", "estradiol",
    "ethinylestradiol", "estriol", "17beta-estradiol",
    "progesterone", "progesterona", "progestin", "progestogen",
    "androgen", "androgens", "androgeno",
    "endocrine disrupting", "endocrine disruptor",
    "disruptor endocrino", "disruptores endocrinos",
]

# ── B) Medio acuoso ──────────────────────────────────────────────────────────
KW_AGUA = [
    "water", "wastewater", "waste water", "agua", "aguas",
    "agua residual", "aguas residuales", "efluente", "solucion acuosa",
    "medio acuoso", "effluent", "aqueous", "aqueous solution",
    "surface water", "groundwater", "river water", "lake water",
    "drinking water", "sewage", "wwtp", "wastewater treatment plant",
    "industrial wastewater", "hospital wastewater", "municipal wastewater",
    "synthetic wastewater", "tratamiento de aguas",
]

# ── C) Adsorción / bioadsorbentes / parámetros cuantitativos ─────────────────
KW_ADSORCION = [
    "adsorption", "adsorbent", "adsorcion", "adsorbente",
    "sorption", "biosorption", "biosorcion",
    "removal", "remocion", "elimination", "eliminacion",
    "biochar", "activated carbon", "carbon activado", "carbón activado",
    "mof", "metal-organic framework", "metal organic framework",
    "nanocomposite", "nanoparticle", "nanomaterial",
    "biopolymer", "chitosan", "quitosano", "alginate", "alginato",
    "cellulose", "celulosa", "lignin", "lignina",
    "zeolite", "zeolita", "clay", "bentonite",
    "qmax", "qe", "mg/g", "mg g-1",
    "adsorption capacity", "capacidad de adsorcion",
    "removal efficiency", "percentage removal", "porcentaje de remocion",
    "langmuir", "freundlich", "temkin",
    "isotherm", "isoterma",
    "kinetic", "kinetics", "cinetica",
    "pseudo-first-order", "pseudo second order", "pfo", "pso",
    "bet surface area", "surface area", "area superficial",
    "pore size", "pore volume", "porosity",
    "ftir", "xps", "functional group", "grupos funcionales",
    "regeneration", "reusability", "desorption",
]

# ── D) Contaminantes a EXCLUIR (criterio exclusión 3) ────────────────────────
KW_EXCLUIR_CONTAM = [
    "pfas", "perfluoro", "perfluorinated",
    "pesticide", "pesticides", "pesticida", "pesticidas",
    "herbicide", "herbicides", "herbicida",
    "heavy metal", "metales pesados", "cadmium", "lead",
    "mercury", "arsenic", "chromium", "nickel",
    "microplastic", "microplastics", "microplastico",
    "oil spill", "petroleum", "crude oil",
    "dye", "dyes", "tinte", "tintes", "methylene blue", "rhodamine",
]

# ── E) Tipos de estudio a EXCLUIR ─────────────────────────────────────────────
KW_EXCLUIR_ESTUDIO = [
    "sensor", "biosensor", "fluorescence detection",
    "colorimetric detection", "luminescent",
    "drug delivery", "nanocarrier", "controlled release",
    "pharmacokinetic", "clinical trial", "in vivo", "animal model",
    "cell line", "qpcr", "rt-qpcr", "integron", "sars-cov-2",
    "antimicrobial resistance gene", "16s rrna",
    "advanced oxidation", "fenton", "electrochemical degradation",
    "membrane filtration", "reverse osmosis",
]

# ── F) Tipos documentales a EXCLUIR ──────────────────────────────────────────
KW_EXCLUIR_DOC = [
    "conference", "proceedings", "conference paper",
    "editorial", "letter", "short communication",
    "erratum", "corrigendum", "retracted", "retraction",
    "patent", "preprint", "biorxiv",
]

# Compilar expresiones regulares (una sola vez para mayor velocidad)
def compilar_regex(lista_kw):
    escapados = [re.escape(normalizar(k)) for k in lista_kw if k.strip()]
    patron = r"(" + "|".join(escapados) + r")"
    return re.compile(patron, re.IGNORECASE)

RX_OBJETIVO  = compilar_regex(KW_OBJETIVO)
RX_AGUA      = compilar_regex(KW_AGUA)
RX_ADSORCION = compilar_regex(KW_ADSORCION)
RX_EXC_C     = compilar_regex(KW_EXCLUIR_CONTAM)
RX_EXC_E     = compilar_regex(KW_EXCLUIR_ESTUDIO)
RX_EXC_D     = compilar_regex(KW_EXCLUIR_DOC)

# ─────────────────────────────────────────────────────────────────────────────
# 7. SCORING Y CLASIFICACIÓN
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4/7] Calculando scores y clasificando artículos...")

def contar_hits(rx, texto):
    if not texto:
        return 0
    return len(rx.findall(texto))

df_sin_dup["hits_objetivo"]  = df_sin_dup["texto_busqueda"].apply(lambda t: contar_hits(RX_OBJETIVO, t))
df_sin_dup["hits_agua"]      = df_sin_dup["texto_busqueda"].apply(lambda t: contar_hits(RX_AGUA, t))
df_sin_dup["hits_adsorcion"] = df_sin_dup["texto_busqueda"].apply(lambda t: contar_hits(RX_ADSORCION, t))

df_sin_dup["exc_contam"]  = df_sin_dup["texto_busqueda"].apply(lambda t: 1 if RX_EXC_C.search(t) else 0)
df_sin_dup["exc_estudio"] = df_sin_dup["texto_busqueda"].apply(lambda t: 1 if RX_EXC_E.search(t) else 0)
df_sin_dup["exc_doc"]     = df_sin_dup["texto_busqueda"].apply(lambda t: 1 if RX_EXC_D.search(t) else 0)

df_sin_dup["anio_valido"] = df_sin_dup["year"].between(YEAR_MIN, YEAR_MAX, inclusive="both").fillna(False)

# Score ponderado
df_sin_dup["score"] = (
    df_sin_dup["hits_objetivo"]  * 4 +
    df_sin_dup["hits_agua"]      * 2 +
    df_sin_dup["hits_adsorcion"] * 3
    - df_sin_dup["exc_contam"]   * 8
    - df_sin_dup["exc_estudio"]  * 6
    - df_sin_dup["exc_doc"]      * 6
)

# Regla AND mínima (los tres bloques positivos + año válido)
df_sin_dup["pasa_regla_core"] = (
    (df_sin_dup["hits_objetivo"]  > 0) &
    (df_sin_dup["hits_agua"]      > 0) &
    (df_sin_dup["hits_adsorcion"] > 0) &
    (df_sin_dup["anio_valido"]    == True)
)

# Razones explicadas (para transparencia PRISMA)
def generar_razones(fila):
    razones = []
    if not fila["anio_valido"]:
        razones.append(f"EXCL: año fuera de {YEAR_MIN}–{YEAR_MAX}")
    if fila["exc_doc"]:
        razones.append("EXCL: tipo documental (conferencia/editorial/patente/erratum)")
    if fila["exc_contam"]:
        razones.append("EXCL: contaminante fuera de foco (pesticida/metal/colorante/PFAS)")
    if fila["exc_estudio"]:
        razones.append("EXCL: tipo de estudio fuera de foco (sensor/biomédico/genética/AOP)")
    if fila["hits_objetivo"] == 0:
        razones.append("EXCL: no menciona antibiótico ni hormona")
    if fila["hits_agua"] == 0:
        razones.append("EXCL: no menciona medio acuoso")
    if fila["hits_adsorcion"] == 0:
        razones.append("EXCL: no menciona adsorción ni adsorbente")
    if not razones and fila["pasa_regla_core"]:
        razones.append("INCLUIDO: cumple todos los criterios")
    return " | ".join(razones) if razones else "REVISAR MANUALMENTE"

df_sin_dup["razones"] = df_sin_dup.apply(generar_razones, axis=1)

# Etiqueta final
def etiquetar(fila):
    if fila["exc_doc"] or fila["exc_contam"]:
        return "EXCLUIDO"
    if fila["exc_estudio"] and fila["score"] <= 2:
        return "EXCLUIDO"
    if not fila["anio_valido"]:
        return "EXCLUIDO"
    if fila["pasa_regla_core"] and fila["score"] >= 12:
        return "INCLUIDO_ALTA"
    if fila["pasa_regla_core"] and fila["score"] >= 7:
        return "INCLUIDO_MEDIA"
    if fila["score"] >= 3:
        return "PRIORIDAD_BAJA"
    return "EXCLUIDO"

df_sin_dup["etiqueta"] = df_sin_dup.apply(etiquetar, axis=1)

print("      Distribución de etiquetas:")
for etiq, n in df_sin_dup["etiqueta"].value_counts().items():
    print(f"        {etiq:<20}: {n:>6,}")

# ─────────────────────────────────────────────────────────────────────────────
# 8. EXTRACCIÓN DE DATOS CUANTITATIVOS
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5/7] Extrayendo datos cuantitativos...")

def extraer_qmax(texto):
    """Extrae el valor de qmax (capacidad máxima de adsorción en mg/g)."""
    patron = r"qmax[^0-9]{0,10}([\d]+\.?[\d]*)"
    m = re.search(patron, texto)
    return float(m.group(1)) if m else None

def extraer_remocion(texto):
    """Extrae el % de remoción reportado."""
    patron = r"([\d]{1,3}\.?[\d]*)\s*%\s*(removal|remocion|remoção|eliminacion)"
    m = re.search(patron, texto)
    return float(m.group(1)) if m else None

def detectar_isoterma(texto):
    """Detecta el modelo de isoterma de adsorción utilizado."""
    if "langmuir" in texto and "freundlich" in texto:
        return "Langmuir + Freundlich"
    if "langmuir" in texto:
        return "Langmuir"
    if "freundlich" in texto:
        return "Freundlich"
    if "temkin" in texto:
        return "Temkin"
    if "sips" in texto:
        return "Sips"
    return None

def detectar_cinetica(texto):
    """Detecta el modelo cinético utilizado."""
    pso = bool(re.search(r"pseudo.second.order|pso\b", texto))
    pfo = bool(re.search(r"pseudo.first.order|pfo\b", texto))
    if pso and pfo:
        return "PFO + PSO"
    if pso:
        return "PSO"
    if pfo:
        return "PFO"
    return None

def tiene_datos_cuantitativos(texto):
    """Detecta si el texto reporta al menos un dato cuantitativo relevante."""
    patrones = [
        r"\bqmax\b", r"\bqe\b", r"\bmg\s*/\s*g\b",
        r"\bmg\s*g-?1\b", r"%\s*removal", r"removal efficiency",
        r"langmuir", r"freundlich", r"pseudo.second.order", r"pseudo.first.order",
    ]
    return any(re.search(p, texto) for p in patrones)

df_sin_dup["qmax_mg_g"]     = df_sin_dup["texto_busqueda"].apply(extraer_qmax)
df_sin_dup["remocion_pct"]  = df_sin_dup["texto_busqueda"].apply(extraer_remocion)
df_sin_dup["isoterma"]      = df_sin_dup["texto_busqueda"].apply(detectar_isoterma)
df_sin_dup["cinetica"]      = df_sin_dup["texto_busqueda"].apply(detectar_cinetica)
df_sin_dup["tiene_cuant"]   = df_sin_dup["texto_busqueda"].apply(tiene_datos_cuantitativos)

# ─────────────────────────────────────────────────────────────────────────────
# 9. DETECCIÓN DE PAÍS Y FAMILIA DE ADSORBENTE
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6/7] Detectando país y tipo de adsorbente...")

# ── País ─────────────────────────────────────────────────────────────────────
lista_paises = []
for c in pycountry.countries:
    lista_paises.append(normalizar(c.name))
    if hasattr(c, "official_name"):
        lista_paises.append(normalizar(c.official_name))
lista_paises = list(set(lista_paises))

ALIAS_PAISES = {
    "usa": "united states", "u.s.a": "united states", "u.s": "united states",
    "uk": "united kingdom", "england": "united kingdom",
    "scotland": "united kingdom", "wales": "united kingdom",
    "brasil": "brazil", "mexico": "mexico", "españa": "spain",
    "pr china": "china", "people s republic of china": "china",
    "south korea": "korea republic of",
}

def detectar_pais(texto):
    """Detecta el país de afiliación desde cualquier campo de texto."""
    texto = normalizar(texto)
    if not texto:
        return None
    for alias, estandar in ALIAS_PAISES.items():
        texto = texto.replace(alias, estandar)
    encontrados = [p for p in lista_paises if re.search(r"\b" + re.escape(p) + r"\b", texto)]
    return encontrados[-1] if encontrados else None

# Construir texto de afiliación combinando columnas disponibles
def texto_afiliacion(fila):
    campos = ["affiliations", "addresses", "address", "notes", "journal_name"]
    partes = []
    for campo in campos:
        if campo in fila.index and fila[campo] is not None:
            val = fila[campo]
            if isinstance(val, list):
                val = " ".join(str(v) for v in val)
            partes.append(str(val))
    return " | ".join(partes)

df_sin_dup["texto_afil"]  = df_sin_dup.apply(texto_afiliacion, axis=1)
df_sin_dup["pais"]        = df_sin_dup["texto_afil"].apply(detectar_pais)

# ── Familia de adsorbente ─────────────────────────────────────────────────────
FAMILIAS_ADSORBENTE = {
    "Carbón activado": [
        "activated carbon", "carbon activado", "carbón activado",
        "granular activated carbon", "powdered activated carbon", "pac", "gac",
    ],
    "Biochar": [
        "biochar", "biocarbon", "char", "carbonized biomass",
        "pirolisis", "pirolizado",
    ],
    "MOF": [
        "mof", "metal-organic framework", "metal organic framework",
        "zeolitic imidazolate", "zif",
    ],
    "Nanocompuesto": [
        "nanocomposite", "nano-composite", "nanoparticle", "nanomaterial",
        "graphene oxide", "carbon nanotube", "cnt",
    ],
    "Biopolímero": [
        "biopolymer", "chitosan", "quitosano", "alginate", "alginato",
        "cellulose", "celulosa", "starch", "almidon", "lignin", "lignina",
    ],
    "Arcilla / Zeolita": [
        "clay", "zeolite", "zeolita", "bentonite", "montmorillonite",
    ],
    "Hidrogel / Polímero": [
        "hydrogel", "polymer", "polimero", "resin", "resina",
    ],
}

def detectar_familia_adsorbente(texto):
    """Devuelve la familia principal de adsorbente detectada."""
    for familia, kws in FAMILIAS_ADSORBENTE.items():
        for kw in kws:
            if re.search(r"\b" + re.escape(normalizar(kw)) + r"\b", texto):
                return familia
    return None

df_sin_dup["adsorbente"] = df_sin_dup["texto_busqueda"].apply(detectar_familia_adsorbente)

# ─────────────────────────────────────────────────────────────────────────────
# 10. EXPORTAR LOS 4 CSVs
# ─────────────────────────────────────────────────────────────────────────────
print("\n[7/7] Exportando CSVs...")

# ── CSV 1: Todos los artículos con etiqueta y razón (para PRISMA manual) ─────
cols_todos = [
    "title_raw", "year", "journal_raw", "doi_raw", "autor1",
    "etiqueta", "score", "razones",
    "hits_objetivo", "hits_agua", "hits_adsorcion",
    "exc_contam", "exc_estudio", "exc_doc", "anio_valido",
    "dup_doi", "dup_fuzzy",
]
# Añadir sólo las columnas que existen
cols_todos = [c for c in cols_todos if c in df_sin_dup.columns]

ruta1 = os.path.join(OUTPUT_DIR, "01_todos_los_articulos.csv")
df_sin_dup[cols_todos].to_csv(ruta1, index=False, encoding="utf-8-sig")
print(f"      ✅ {ruta1}  ({len(df_sin_dup):,} registros)")

# ── CSV 2: Flujo PRISMA ───────────────────────────────────────────────────────
conteos_etiq = df_sin_dup["etiqueta"].value_counts().to_dict()

prisma = pd.DataFrame([
    {"etapa": "Registros totales cargados del RIS",           "n": total_cargados},
    {"etapa": "Duplicados eliminados (DOI exacto)",           "n": int(n_dup_doi)},
    {"etapa": "Duplicados eliminados (título fuzzy)",         "n": int(n_dup_fuzzy)},
    {"etapa": "Registros tras deduplicación",                 "n": len(df_sin_dup)},
    {"etapa": "EXCLUIDOS (total)",                            "n": conteos_etiq.get("EXCLUIDO", 0)},
    {"etapa": "  — Año fuera de rango",                      "n": int((~df_sin_dup["anio_valido"]).sum())},
    {"etapa": "  — Tipo documental inadecuado",              "n": int(df_sin_dup["exc_doc"].sum())},
    {"etapa": "  — Contaminante fuera de foco",              "n": int(df_sin_dup["exc_contam"].sum())},
    {"etapa": "  — Tipo de estudio fuera de foco",           "n": int(df_sin_dup["exc_estudio"].sum())},
    {"etapa": "INCLUIDOS ALTA relevancia",                    "n": conteos_etiq.get("INCLUIDO_ALTA", 0)},
    {"etapa": "INCLUIDOS MEDIA relevancia",                   "n": conteos_etiq.get("INCLUIDO_MEDIA", 0)},
    {"etapa": "PRIORIDAD BAJA (revisar manualmente)",         "n": conteos_etiq.get("PRIORIDAD_BAJA", 0)},
])

ruta2 = os.path.join(OUTPUT_DIR, "02_prisma_flujo.csv")
prisma.to_csv(ruta2, index=False, encoding="utf-8-sig")
print(f"      ✅ {ruta2}  ({len(prisma)} filas)")

# ── CSV 3: Bibliométrico (solo artículos incluidos) ───────────────────────────
df_incluidos = df_sin_dup[
    df_sin_dup["etiqueta"].isin(["INCLUIDO_ALTA", "INCLUIDO_MEDIA"])
].copy()

cols_biblio = [
    "title_raw", "year", "journal_raw", "doi_raw", "autor1",
    "pais", "adsorbente", "etiqueta", "score",
]
cols_biblio = [c for c in cols_biblio if c in df_incluidos.columns]

ruta3 = os.path.join(OUTPUT_DIR, "03_bibliometrico.csv")
df_incluidos[cols_biblio].to_csv(ruta3, index=False, encoding="utf-8-sig")
print(f"      ✅ {ruta3}  ({len(df_incluidos):,} artículos incluidos)")

# ── CSV 4: Datos cuantitativos (solo incluidos con al menos un dato) ──────────
df_cuant = df_incluidos[df_incluidos["tiene_cuant"] == True].copy()

cols_cuant = [
    "title_raw", "year", "journal_raw", "doi_raw",
    "pais", "adsorbente",
    "qmax_mg_g", "remocion_pct", "isoterma", "cinetica",
    "etiqueta", "score",
]
cols_cuant = [c for c in cols_cuant if c in df_cuant.columns]

ruta4 = os.path.join(OUTPUT_DIR, "04_datos_cuantitativos.csv")
df_cuant[cols_cuant].to_csv(ruta4, index=False, encoding="utf-8-sig")
print(f"      ✅ {ruta4}  ({len(df_cuant):,} artículos con datos cuantitativos)")

# ─────────────────────────────────────────────────────────────────────────────
# 11. RESUMEN FINAL EN CONSOLA
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  RESUMEN FINAL")
print("=" * 65)
print(f"  Registros cargados            : {total_cargados:>7,}")
print(f"  Duplicados eliminados (DOI)   : {n_dup_doi:>7,}")
print(f"  Duplicados eliminados (fuzzy) : {n_dup_fuzzy:>7,}")
print(f"  Registros únicos analizados   : {len(df_sin_dup):>7,}")
print(f"  EXCLUIDOS                     : {conteos_etiq.get('EXCLUIDO', 0):>7,}")
print(f"  INCLUIDOS (alta + media)      : {len(df_incluidos):>7,}")
print(f"  PRIORIDAD BAJA (revisar)      : {conteos_etiq.get('PRIORIDAD_BAJA', 0):>7,}")
print(f"  Con datos cuantitativos       : {len(df_cuant):>7,}")
print(f"\n  Países detectados (top 5):")
if "pais" in df_incluidos.columns:
    for pais, n in df_incluidos["pais"].value_counts().head(5).items():
        print(f"    {str(pais):<30} : {n}")
print(f"\n  Adsorbentes más frecuentes (top 5):")
if "adsorbente" in df_incluidos.columns:
    for ads, n in df_incluidos["adsorbente"].value_counts().head(5).items():
        print(f"    {str(ads):<30} : {n}")
print("=" * 65)
print(f"  Archivos guardados en: ./{OUTPUT_DIR}/")
print("=" * 65)
