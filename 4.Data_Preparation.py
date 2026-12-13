
# -*- coding: utf-8 -*-
"""Data preparation for EvolveGCN dynamic technology convergence prediction.

1. Recursively scan Output and its subfolders.
2. Identify, validate and reuse existing data.
3. Construct missing dynamic IPC technology association networks.
4. Calculate dynamic node features.
5. Construct future technology convergence labels.
6. Generate NPZ data for EvolveGCN.
7. Check data quality.
8. Support caching and resuming interrupted computations.

This script does not train the EvolveGCN model."""

from pathlib import Path
from collections import defaultdict
from itertools import combinations

import os
import re
import json
import hashlib
import warnings

import numpy as np
import pandas as pd
import networkx as nx

from scipy.stats import entropy
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

import joblib

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 1. Parameter settings
# ============================================================

DATA_DIR = Path(
    'F:\\\u8bba\u6587\\20261012\\\u4f4e\u78b3\u6280\u672f\\Patent\\\u6570\u636e'
)

OUTPUT_ROOT = DATA_DIR / "Output"

INPUT_FILE = DATA_DIR / '\u4e3b\u9898.xlsx'

RESULT_DIR = OUTPUT_ROOT / "EvolveGCN_Data"

GRAPH_DIR = RESULT_DIR / "EvolveGCN_snapshots"

ADJ_DIR = RESULT_DIR / "Adjacency"

CACHE_DIR = RESULT_DIR / "Cache"

if not OUTPUT_ROOT.is_dir():
    raise FileNotFoundError(
        f"Output folder does not exist: {OUTPUT_ROOT}"
    )

for folder in [
    RESULT_DIR,
    GRAPH_DIR,
    ADJ_DIR,
    CACHE_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)


# ---------------- Temporal parameters ----------------

MIN_YEAR = 2010

MAX_YEAR = 2024

# Last patent application year confirmed to have complete coverage
# Modify this parameter if patent data for 2024 are incomplete
COMPLETE_THROUGH = 2024

WINDOW_SIZE = 3

HORIZON = 3

START_YEAR = MIN_YEAR + WINDOW_SIZE - 1


# ---------------- Network parameters ----------------

TOP_K = 5

RESOLUTION = 1.0

RANDOM_STATE = 42

INDUSTRIES = [
    '\u94a2\u94c1',
    '\u5efa\u6750',
    '\u6709\u8272',
    '\u5316\u5de5',
    '\u77f3\u5316',
    '\u7535\u529b',
    '\u7164\u70ad'
]


# ---------------- Reuse parameters ----------------

# False: prioritize reuse of existing data
# True: force recalculation
FORCE_REBUILD = False

# Whether to reuse legacy files lacking complete provenance
# Only after manually confirming that legacy source data and calculation definitions
# are identical to this script, set this to True
TRUST_LEGACY_DATA = False

# Whether to compute betweenness centrality
COMPUTE_BETWEENNESS = True

# Whether to export each network adjacency matrix
EXPORT_ADJACENCY = True


# ---------------- Label definition ----------------

# cooccurrence：
# First co-occurrence of two secondary technology topics in a patent
#
# new_link：
# First observed new edge in the IPC technology association network
#
# Recommended mode: cooccurrence
# new_link can only be interpreted as prediction of technology association potential

LABEL_MODE = "cooccurrence"


# ---------------- Temporal dataset splitting ----------------

TRAIN_LABEL_END = 2018

VALIDATION_YEAR = 2018

TEST_YEAR = 2021

TRAIN_FEATURE_END = TRAIN_LABEL_END - HORIZON


# ---------------- Node features ----------------

NODE_FEATURES = [
    "Patent_count",
    "Annual_count",
    "Cumulative_count",
    "Growth_rate",
    "Zero_base",
    "Technology_age",
    "IPC_count",
    "IPC_entropy",
    "IPC_HHI",
    "Applicant_count",
    "New_applicant_count",
    "Degree",
    "Strength",
    "PageRank",
    "Betweenness",
    "Clustering",
    "Community_size",
    "Participation",
    "Cross_community_ratio"
]

LOG_FEATURES = [
    "Patent_count",
    "Annual_count",
    "Cumulative_count",
    "Technology_age",
    "IPC_count",
    "Applicant_count",
    "New_applicant_count",
    "Degree",
    "Strength",
    "Community_size"
]

np.random.seed(RANDOM_STATE)

if LABEL_MODE not in {"cooccurrence", "new_link"}:
    raise ValueError('Invalid LABEL_MODE')

print("=" * 70)
print('EvolveGCN dynamic network data preparation')
print("=" * 70)

print('Source data directory: ', DATA_DIR)
print('Existing results directory: ', OUTPUT_ROOT)
print('Current output directory: ', RESULT_DIR)


# ============================================================
# 2. General helper functions
# ============================================================

def save_csv(data, path):

    data.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


def read_csv_auto(path, **kwargs):

    for encoding in [
        "utf-8-sig",
        "utf-8",
        "gb18030"
    ]:

        try:

            return pd.read_csv(
                path,
                encoding=encoding,
                **kwargs
            )

        except UnicodeDecodeError:

            continue

    raise ValueError(f"Cannot read file: {path}")


def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def object_hash(obj):

    text = json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        default=str
    )

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def dataframe_hash(df):

    values = pd.util.hash_pandas_object(
        df,
        index=False
    ).to_numpy()

    digest = hashlib.sha256()

    digest.update(
        json.dumps(
            list(df.columns),
            ensure_ascii=False
        ).encode("utf-8")
    )

    digest.update(values.tobytes())

    return digest.hexdigest()


def atomic_dump(obj, path):

    temp = path.with_name(
        path.name + ".tmp"
    )

    joblib.dump(obj, temp)

    os.replace(temp, path)


def read_json(path):

    try:

        with open(
            path,
            "r",
            encoding="utf-8-sig"
        ) as f:

            return json.load(f)

    except Exception:

        return {}


def clean_text(value):

    if pd.isna(value):
        return ""

    return re.sub(
        r"\s+",
        " ",
        str(value)
    ).strip()


def split_values(value, pattern='[;\uff1b|\\n]+'):

    if isinstance(value, (list, tuple, set)):

        return sorted(set(
            str(x).strip()
            for x in value
            if str(x).strip()
        ))

    if pd.isna(value):

        return []

    return sorted(set(

        clean_text(x)

        for x in re.split(pattern, str(value))

        if clean_text(x)

        and clean_text(x).lower()
        not in {"nan", "none", "null", "-1"}

    ))


def split_industries(value):

    values = split_values(
        value,
        '[;\uff1b,\uff0c\u3001|\\n]+'
    )

    aliases = {
        '\u6709\u8272\u91d1\u5c5e': '\u6709\u8272',
        '\u6709\u8272\u91d1\u5c5e\u884c\u4e1a': '\u6709\u8272',
        '\u94a2\u94c1\u884c\u4e1a': '\u94a2\u94c1',
        '\u5efa\u6750\u884c\u4e1a': '\u5efa\u6750',
        '\u5316\u5de5\u884c\u4e1a': '\u5316\u5de5',
        '\u77f3\u5316\u884c\u4e1a': '\u77f3\u5316',
        '\u7535\u529b\u884c\u4e1a': '\u7535\u529b',
        '\u7164\u70ad\u884c\u4e1a': '\u7164\u70ad'
    }

    values = [
        aliases.get(x, x)
        for x in values
    ]

    return sorted(set(
        x for x in values
        if x in INDUSTRIES
    ))


def extract_ipc(value):

    if pd.isna(value):
        return []

    return sorted(set(

        re.findall(

            r"[A-HY]\d{2}[A-Z]",

            str(value).upper()

        )

    ))


def union_lists(series):

    result = set()

    for values in series:

        if isinstance(values, (list, tuple, set)):

            result.update(values)

    return sorted(result)


def assign_split(year):

    if year + HORIZON <= TRAIN_LABEL_END:

        return "train"

    if year == VALIDATION_YEAR:

        return "validation"

    if year == TEST_YEAR:

        return "test"

    if year == MAX_YEAR:

        return "forecast"

    return "context_only"


def make_edge_array(values):

    return np.asarray(
        values,
        dtype=np.int64
    ).reshape(-1, 2).T


reuse_log = []


def log_reuse(category, status, path="", detail=""):

    reuse_log.append({

        '\u6570\u636e\u7c7b\u522b': category,

        '\u5904\u7406\u65b9\u5f0f': status,

        '\u6570\u636e\u6765\u6e90': str(path),

        '\u8bf4\u660e': detail

    })


# ============================================================
# 3. Recursively scan the Output folder
# ============================================================

print('\n[Step 1] Scan existing research data')

SUPPORTED_SUFFIX = {
    ".csv",
    ".xlsx",
    ".xls",
    ".npz",
    ".npy",
    ".json",
    ".pkl",
    ".parquet",
    ".py"
}

inventory_rows = []

for path in OUTPUT_ROOT.rglob("*"):

    if not path.is_file():
        continue

    if CACHE_DIR in path.parents:
        continue

    if path.name.startswith("~$"):
        continue

    if path.suffix.lower() not in SUPPORTED_SUFFIX:
        continue

    inventory_rows.append({

        "filename": path.name,

        "suffix": path.suffix.lower(),

        "folder": str(path.parent),

        "path": str(path),

        "size_MB": round(
            path.stat().st_size / 1024**2,
            4
        ),

        "modified_time": pd.Timestamp(
            path.stat().st_mtime,
            unit="s"
        )

    })

file_inventory = pd.DataFrame(

    inventory_rows,

    columns=[
        "filename",
        "suffix",
        "folder",
        "path",
        "size_MB",
        "modified_time"
    ]

)

save_csv(
    file_inventory,
    RESULT_DIR / "Existing_file_inventory.csv"
)

print('Files found: ', len(file_inventory))


# ============================================================
# 4. Identify existing result files
# ============================================================

FILE_RULES = {

    '\u4e3b\u9898\u8bc6\u522b\u7ed3\u679c': [
        '\u4e3b\u9898\u8bc6\u522b\u548c\u805a\u7c7b\u7ed3\u679c'
    ],

    '\u4e3b\u9898\u7f16\u53f7': [
        '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7\u5bf9\u7167\u8868',
        "Topic_mapping"
    ],

    '\u4e3b\u9898IPC\u77e9\u9635': [
        '\u4e3b\u9898IPC\u4e13\u5229\u6570\u77e9\u9635'
    ],

    'IPC\u76f8\u4f3c\u5ea6': [
        '\u5b8c\u6574IPC\u76f8\u4f3c\u5ea6\u77e9\u9635'
    ],

    'Louvain\u793e\u533a': [
        '\u8282\u70b9\u4e0eLouvain\u793e\u533a'
    ],

    '\u6280\u672f\u7f51\u7edc\u8fb9': [
        '\u4e3b\u9898\u8fde\u63a5\u8fb9'
    ],

    '\u4e8c\u7ea7\u90bb\u63a5\u77e9\u9635': [
        'TopK\u7f51\u7edc\u90bb\u63a5\u77e9\u9635'
    ],

    '\u4e00\u7ea7\u90bb\u63a5\u77e9\u9635': [
        '\u4e00\u7ea7\u4e3b\u9898\u90bb\u63a5\u77e9\u9635'
    ],

    '\u5b8f\u89c2\u7f51\u7edc\u7279\u5f81': [
        '\u4e00\u7ea7\u4e3b\u9898\u7f51\u7edc\u7279\u5f81'
    ],

    '\u52a8\u6001\u8282\u70b9': [
        "Dynamic_nodes"
    ],

    '\u52a8\u6001\u8fb9': [
        "Dynamic_edges"
    ],

    '\u52a8\u6001\u90bb\u63a5\u77e9\u9635': [
        "_adjacency"
    ],

    '\u878d\u5408\u6807\u7b7e': [
        "Fusion_labels"
    ],

    '\u878d\u5408\u4e8b\u4ef6': [
        "Observed_fusion_events"
    ],

    '\u4e13\u5229\u6e05\u6d17\u6570\u636e': [
        "Patent_data"
    ],

    '\u7279\u5f81\u914d\u7f6e': [
        "Feature_config"
    ],

    '\u5feb\u7167\u6e05\u5355': [
        "Snapshot_manifest"
    ]

}

existing_files = defaultdict(list)

for row in file_inventory.to_dict("records"):

    path = Path(row["path"])

    for category, keywords in FILE_RULES.items():

        if any(
            key.lower() in path.name.lower()
            for key in keywords
        ):

            existing_files[category].append(path)

recognized_rows = []

for category, paths in existing_files.items():

    for path in sorted(paths):

        recognized_rows.append({

            "category": category,

            "filename": path.name,

            "path": str(path)

        })

recognized_files = pd.DataFrame(

    recognized_rows,

    columns=["category", "filename", "path"]

)

save_csv(

    recognized_files,

    RESULT_DIR / "Existing_data_inventory.csv"

)

print('\nExisting data identification results: ')

for category, paths in existing_files.items():

    print(f"{category}: {len(paths)} files")


# ============================================================
# 5. Load existing technology topic IDs
# ============================================================

print('\n[Step 2] Load existing technology topic IDs')

topic_to_id = {}

mapping_source = None

mapping_candidates = sorted(

    existing_files.get('\u4e3b\u9898\u7f16\u53f7', []),

    key=lambda p: (

        p.name != '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7\u5bf9\u7167\u8868.csv',

        "EvolveGCN_Data" in p.parts,

        str(p)

    )

)

for path in mapping_candidates:

    if path.suffix.lower() != ".csv":
        continue

    mapping = read_csv_auto(path, dtype=str)

    if {

        '\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0',
        '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7'

    }.issubset(mapping.columns):

        names = mapping['\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0']

        ids = mapping['\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7']

    elif {

        "topic_name",
        "topic_id"

    }.issubset(mapping.columns):

        names = mapping["topic_name"]

        ids = mapping["topic_id"]

    else:

        continue

    checked = pd.DataFrame({

        "name": names.map(clean_text),

        "id": pd.to_numeric(
            ids,
            errors="coerce"
        )

    }).dropna()

    checked = checked.loc[
        checked["name"].ne("")
    ].copy()

    if (
        (checked["id"] % 1 != 0).any()
        or checked["id"].lt(0).any()
    ):
        continue

    checked["id"] = checked["id"].astype(int)

    checked = checked.drop_duplicates()

    if (

        checked["name"].duplicated().any()

        or checked["id"].duplicated().any()

    ):

        raise ValueError(
            f"Conflicting topic ID mapping: {path}"
        )

    if checked.empty:
        continue

    topic_to_id = dict(zip(

        checked["name"],

        checked["id"]

    ))

    mapping_source = path

    print('[Reuse] Topic IDs: ', path)

    log_reuse(

        '\u6280\u672f\u4e3b\u9898\u7f16\u53f7',

        '\u590d\u7528',

        path,

        'Reuse existing secondary technology topic IDs'

    )

    break

if not topic_to_id:

    print('No existing IDs found; creating standardized IDs')


# ============================================================
# 6. Locate original patent topic file
# ============================================================

if not INPUT_FILE.is_file():

    candidates = sorted(

        DATA_DIR.rglob('\u4e3b\u9898.xlsx')

    )

    if len(candidates) == 1:

        INPUT_FILE = candidates[0]

    elif len(candidates) > 1:

        raise ValueError(

            'Multiple topic workbooks found; specify INPUT_FILE: \n'

            + "\n".join(map(str, candidates))

        )

    else:

        raise FileNotFoundError(

            f"Original patent topic file not found: {INPUT_FILE}"

        )

SOURCE_HASH = file_hash(INPUT_FILE)

MAPPING_HASH = object_hash(topic_to_id)

# Record network and convergence label parameters separately.
# Changing the prediction horizon does not require rebuilding dynamic IPC networks.

NETWORK_CONFIG = {

    "schema_version": "EvolveGCN_network_v3",

    "source_hash": SOURCE_HASH,

    "mapping_hash": MAPPING_HASH,

    "min_year": MIN_YEAR,

    "max_year": MAX_YEAR,

    "window_size": WINDOW_SIZE,

    "top_k": TOP_K,

    "resolution": RESOLUTION,

    "random_state": RANDOM_STATE,

    "compute_betweenness": COMPUTE_BETWEENNESS,

    "industries": INDUSTRIES,

    "node_features": NODE_FEATURES

}

NETWORK_KEY = object_hash(
    NETWORK_CONFIG
)[:20]

NETWORK_CACHE = CACHE_DIR / NETWORK_KEY

NETWORK_CACHE.mkdir(exist_ok=True)

print('Source data: ', INPUT_FILE)

print('Network cache ID: ', NETWORK_KEY)


# ============================================================
# 7. Load or clean original patent data
# ============================================================

print('\n[Step 3] Prepare base patent data')

PATENT_CACHE = NETWORK_CACHE / "patent_clean.pkl"

PATENT_COLUMNS = [

    "patent_id",
    "year",
    "industry",
    "topic",
    "topic_id",
    "ipc",
    "parent",
    "applicant"

]


def validate_patent(data):

    if not set(PATENT_COLUMNS).issubset(
        data.columns
    ):

        return False

    if data.empty:

        return False

    if data.duplicated([

        "patent_id",
        "year",
        "industry",
        "topic_id"

    ]).any():

        return False

    if not data["year"].between(
        MIN_YEAR,
        MAX_YEAR
    ).all():

        return False

    if not data["industry"].isin(
        INDUSTRIES
    ).all():

        return False

    if data.groupby(
        "patent_id"
    )["year"].nunique().gt(1).any():

        return False

    if data.groupby(
        "topic_id"
    )["topic"].nunique().gt(1).any():

        return False

    if data.groupby(
        "topic"
    )["topic_id"].nunique().gt(1).any():

        return False

    for row in data[
        ["topic", "topic_id"]
    ].drop_duplicates().itertuples(index=False):

        if row.topic in topic_to_id:

            if topic_to_id[row.topic] != row.topic_id:

                return False

    return True


def clean_patent_csv(path):

    data = read_csv_auto(
        path,
        dtype=str
    )

    if not set(PATENT_COLUMNS).issubset(
        data.columns
    ):

        return None

    data = data[PATENT_COLUMNS].copy()

    data["year"] = pd.to_numeric(
        data["year"],
        errors="raise"
    ).astype(int)

    data["topic_id"] = pd.to_numeric(
        data["topic_id"],
        errors="raise"
    ).astype(int)

    data["ipc"] = data["ipc"].map(
        extract_ipc
    )

    for col in ["applicant", "parent"]:

        data[col] = data[col].map(
            split_values
        )

    return data


patent = None

# ---------------- 7.1 Load validated cache ----------------

if PATENT_CACHE.exists() and not FORCE_REBUILD:

    try:

        cached = joblib.load(PATENT_CACHE)

        if validate_patent(cached):

            patent = cached

            print('[Reuse] Cleaned patent cache')

            log_reuse(
                '\u4e13\u5229\u57fa\u7840\u6570\u636e',
                '\u590d\u7528\u7f13\u5b58',
                PATENT_CACHE
            )

    except Exception as e:

        print('Failed to read patent cache: ', e)


# ---------------- 7.2 Locate existing CSV files ----------------

if patent is None and not FORCE_REBUILD:

    for path in existing_files.get(
        '\u4e13\u5229\u6e05\u6d17\u6570\u636e', []
    ):

        if path.suffix.lower() != ".csv":
            continue

        config = read_json(
            path.parent / "Feature_config.json"
        )

        compatible = (

            config.get("source_hash") == SOURCE_HASH

            and config.get("min_year") == MIN_YEAR

            and config.get("max_year") == MAX_YEAR

        )

        if not compatible and not TRUST_LEGACY_DATA:

            print(
                '[Unverified] Legacy patent data lacks provenance: ',
                path
            )

            continue

        try:

            old = clean_patent_csv(path)

            if old is not None and validate_patent(old):

                patent = old

                print('[Reuse] Existing Patent_data.csv')

                log_reuse(
                    '\u4e13\u5229\u57fa\u7840\u6570\u636e',
                    '\u590d\u7528\u5df2\u6709CSV',
                    path
                )

                break

        except Exception as e:

            print('Legacy patent data validation failed: ', e)


# ---------------- 7.3 Clean data again if missing ----------------

if patent is None:

    print('[Compute] Clean topic workbook')

    raw = pd.read_excel(

        INPUT_FILE,

        sheet_name=0,

        dtype=str

    )

    raw.columns = (
        raw.columns.astype(str).str.strip()
    )

    COLUMN_ALIASES = {

        "patent_id": [
            '\u7533\u8bf7\u53f7',
            '\u4e13\u5229\u7533\u8bf7\u53f7',
            "Patent_ID",
            "patent_id"
        ],

        "year": [
            '\u7533\u8bf7\u5e74\u4efd',
            '\u7533\u8bf7\u5e74',
            '\u5e74\u4efd',
            '\u7533\u8bf7\u65e5\u671f',
            '\u7533\u8bf7\u65e5',
            "Year",
            "year"
        ],

        "industry": [
            '\u5339\u914d\u7edf\u4e00\u884c\u4e1a',
            '\u6240\u5c5e\u884c\u4e1a',
            '\u884c\u4e1a',
            "industry"
        ],

        "topic": [
            '\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0',
            '\u4e8c\u7ea7\u4e3b\u9898',
            "Topic",
            "topic"
        ],

        "parent": [
            '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
            '\u4e00\u7ea7\u4e3b\u9898',
            '\u805a\u7c7b\u7f16\u53f7',
            "parent"
        ],

        "ipc": [
            "IPC",
            'IPC\u5206\u7c7b\u53f7',
            '\u56fd\u9645\u4e13\u5229\u5206\u7c7b\u53f7',
            "ipc"
        ],

        "applicant": [
            '\u7533\u8bf7\u4eba',
            '\u7533\u8bf7\u4eba\u540d\u79f0',
            '\u7533\u8bf7\uff08\u4e13\u5229\u6743\uff09\u4eba',
            "Applicant",
            "applicant"
        ]

    }

    required = {

        "patent_id",
        "year",
        "industry",
        "topic",
        "ipc"

    }

    df = pd.DataFrame(index=raw.index)

    for target, aliases in COLUMN_ALIASES.items():

        source = next(

            (
                col for col in aliases
                if col in raw.columns
            ),

            None

        )

        if source is None:

            if target in required:

                raise ValueError(

                    f"Missing fields: {target}\n"

                    f"Original fields: {raw.columns.tolist()}"

                )

            df[target] = pd.NA

        else:

            df[target] = raw[source]

        print(f"{target:15s} -> {source}")

    # Extract application year

    df["year"] = pd.to_numeric(

        df["year"].astype(str).str.extract(

            r"((?:19|20)\d{2})"

        )[0],

        errors="coerce"

    )

    df = df.dropna(subset=["year"])

    df["year"] = df["year"].astype(int)

    df = df.loc[

        df["year"].between(MIN_YEAR, MAX_YEAR)

    ].copy()

    # Clean application numbers

    df["patent_id"] = (

        df["patent_id"]

        .fillna("")

        .astype(str)

        .str.replace(r"\s+", "", regex=True)

        .str.upper()

    )

    # Split industries, topics, and IPC codes

    df["industry"] = df["industry"].map(
        split_industries
    )

    df["topic"] = df["topic"].map(
        split_values
    )

    df["ipc"] = df["ipc"].map(
        extract_ipc
    )

    df["parent"] = df["parent"].map(

        lambda x: split_values(
            x,
            '[;\uff1b,\uff0c|\\n]+'
        )

    )

    df["applicant"] = df["applicant"].map(
        split_values
    )

    df = df.loc[

        df["patent_id"].ne("")

        & df["industry"].map(bool)

        & df["topic"].map(bool)

    ].copy()

    # Expand industries and topics
    # Merge IPC and applicant records for the same patent

    patent = (

        df.explode("industry")

        .explode("topic")

        .groupby(

            [
                "patent_id",
                "year",
                "industry",
                "topic"
            ],

            as_index=False

        )

        .agg({

            "ipc": union_lists,

            "parent": union_lists,

            "applicant": union_lists

        })

    )

    if patent.empty:

        raise ValueError('No valid patent records')

    # Assign IDs to newly added technology topics

    next_id = max(

        topic_to_id.values(),

        default=0

    ) + 1

    for topic in sorted(
        patent["topic"].unique()
    ):

        if topic not in topic_to_id:

            topic_to_id[topic] = next_id

            next_id += 1

    patent["topic_id"] = (

        patent["topic"]

        .map(topic_to_id)

        .astype(int)

    )

    patent = patent[PATENT_COLUMNS]

    if not validate_patent(patent):

        raise ValueError(
            'Base patent data failed uniqueness or field checks'
        )

    log_reuse(

        '\u4e13\u5229\u57fa\u7840\u6570\u636e',

        '\u91cd\u65b0\u6e05\u6d17',

        INPUT_FILE

    )


# ---------------- 7.4 Save base patent data ----------------

patent = patent.sort_values(

    ["industry", "year", "topic_id", "patent_id"]

).reset_index(drop=True)

atomic_dump(
    patent,
    PATENT_CACHE
)

patent_export = patent.copy()

for col in ["ipc", "parent", "applicant"]:

    patent_export[col] = patent_export[col].map(

        lambda x: ";".join(x)

    )

save_csv(

    patent_export,

    RESULT_DIR / "Patent_data.csv"

)

topic_mapping = (

    patent[["topic_id", "topic"]]

    .drop_duplicates()

    .rename(columns={"topic": "topic_name"})

    .sort_values("topic_id")

)

save_csv(

    topic_mapping,

    RESULT_DIR / "Topic_mapping.csv"

)

id_to_topic = dict(zip(

    topic_mapping["topic_id"],

    topic_mapping["topic_name"]

))

PATENT_DATA_HASH = dataframe_hash(
    patent_export
)

# Update the network fingerprint to prevent reuse of old networks
# after patent IDs or cleaned data change

NETWORK_CONFIG["patent_data_hash"] = PATENT_DATA_HASH

NETWORK_KEY = object_hash(
    NETWORK_CONFIG
)[:20]

NETWORK_CACHE = CACHE_DIR / NETWORK_KEY

NETWORK_CACHE.mkdir(exist_ok=True)

print('Patent records: ', len(patent))

print('Unique patents: ', patent["patent_id"].nunique())

print('Secondary technology topics: ', patent["topic_id"].nunique())


# ============================================================
# 8. Validate dynamic network data
# ============================================================

REQUIRED_NODE_COLUMNS = {

    "industry",

    "year",

    "window_start",

    "window_end",

    "topic_id",

    "Community_id",

    *NODE_FEATURES

}

REQUIRED_EDGE_COLUMNS = {

    "industry",

    "year",

    "source",

    "target",

    "weight"

}

EDGE_COLUMNS = [

    "industry",

    "year",

    "window_start",

    "window_end",

    "source",

    "target",

    "weight"

]


def validate_snapshot(
    nodes,
    edges,
    industry,
    year,
    expected_nodes
):

    if not REQUIRED_NODE_COLUMNS.issubset(
        nodes.columns
    ):

        return False, 'Missing node feature fields'

    if not REQUIRED_EDGE_COLUMNS.issubset(
        edges.columns
    ):

        return False, 'Missing network edge fields'

    if nodes.empty:

        return False, 'No nodes'

    if nodes["topic_id"].duplicated().any():

        return False, 'Duplicate node IDs'

    if set(nodes["topic_id"]) != set(expected_nodes):

        return False, 'Inconsistent node sets'

    if not nodes["industry"].eq(industry).all():

        return False, 'Industry mismatch'

    if not nodes["year"].eq(year).all():

        return False, 'Year mismatch'

    if not nodes["window_start"].eq(
        year - WINDOW_SIZE + 1
    ).all():

        return False, 'Time window mismatch'

    if not nodes["window_end"].eq(year).all():

        return False, 'Time window mismatch'

    if not edges["industry"].eq(industry).all():

        return False, 'Edge industry mismatch'

    if not edges["year"].eq(year).all():

        return False, 'Edge year mismatch'

    if not edges["weight"].gt(0).all():

        return False, 'Nonpositive edge weights found'

    if not edges["weight"].le(1 + 1e-8).all():

        return False, 'Edge weights outside cosine similarity range'

    if not (
        edges["source"] < edges["target"]
    ).all():

        return False, 'Self-loops or invalid undirected edge ordering found'

    if edges.duplicated(
        ["source", "target"]
    ).any():

        return False, 'Duplicate edges found'

    if not set(edges["source"]).issubset(expected_nodes):

        return False, 'Missing source nodes'

    if not set(edges["target"]).issubset(expected_nodes):

        return False, 'Missing target nodes'

    # Verify that degree and weighted degree match actual edges

    G = nx.Graph()

    G.add_nodes_from(expected_nodes)

    for row in edges.itertuples(index=False):

        G.add_edge(

            row.source,

            row.target,

            weight=row.weight

        )

    degree = dict(G.degree())

    strength = dict(G.degree(weight="weight"))

    if not np.allclose(

        nodes["Degree"].to_numpy(dtype=float),

        nodes["topic_id"].map(degree).to_numpy()

    ):

        return False, 'Node degree does not match network edges'

    if not np.allclose(

        nodes["Strength"].to_numpy(dtype=float),

        nodes["topic_id"].map(strength).to_numpy(),

        atol=1e-6

    ):

        return False, 'Weighted degree does not match network edges'

    if nodes["Community_id"].isna().any():

        return False, 'Missing community IDs'

    return True, 'Validation passed'


def compatible_network_config(config):

    required_keys = [

        "source_hash",

        "patent_data_hash",

        "min_year",

        "max_year",

        "window_size",

        "top_k",

        "resolution",

        "random_state",

        "compute_betweenness"

    ]

    return all(

        config.get(key) == NETWORK_CONFIG.get(key)

        for key in required_keys

    )


# ============================================================
# 9. Locate reusable dynamic networks
# ============================================================

print('\n[Step 4] Check existing dynamic network data')

old_networks = []

if not FORCE_REBUILD:

    for node_path in existing_files.get(
        '\u52a8\u6001\u8282\u70b9', []
    ):

        if node_path.suffix.lower() != ".csv":

            continue

        edge_path = (

            node_path.parent / "Dynamic_edges.csv"

        )

        config_path = (

            node_path.parent / "Feature_config.json"

        )

        if not edge_path.is_file():

            continue

        config = read_json(config_path)

        compatible = compatible_network_config(config)

        if not compatible and not TRUST_LEGACY_DATA:

            print(

                '[Unverified] Incomplete dynamic data provenance or parameters: ',

                node_path.parent

            )

            continue

        # Reject explicitly conflicting parameters even if reuse is manually enabled

        conflict = any(

            key in config

            and config[key] != NETWORK_CONFIG[key]

            for key in [

                "source_hash",

                "patent_data_hash",

                "window_size",

                "top_k",

                "resolution",

                "random_state"

            ]

        )

        if conflict:

            print('[Skip] Conflicting network parameters')

            continue

        try:

            old_nodes = read_csv_auto(node_path)

            old_edges = read_csv_auto(edge_path)

            if not REQUIRED_NODE_COLUMNS.issubset(
                old_nodes.columns
            ):

                continue

            if not REQUIRED_EDGE_COLUMNS.issubset(
                old_edges.columns
            ):

                continue

            old_networks.append({

                "nodes": old_nodes,

                "edges": old_edges,

                "path": node_path.parent

            })

            print(

                '[Found] Existing dynamic data for validation: ',

                node_path.parent

            )

        except Exception as e:

            print('Failed to read existing dynamic data: ', e)


# ============================================================
# 10. Dynamic IPC network construction function
# ============================================================

def build_ipc_matrix(data):

    nodes = sorted(
        data["topic_id"].unique()
    )

    expanded = (

        data[

            ["patent_id", "topic_id", "ipc"]

        ]

        .explode("ipc")

        .dropna(subset=["ipc"])

        .drop_duplicates()

    )

    if expanded.empty:

        return pd.DataFrame(
            index=nodes,
            dtype=float
        )

    matrix = (

        expanded.groupby(

            ["topic_id", "ipc"]

        )["patent_id"]

        .nunique()

        .unstack(fill_value=0)

        .reindex(nodes, fill_value=0)

        .sort_index()

    )

    return matrix


def build_topk_graph(ipc_matrix):

    nodes = ipc_matrix.index.tolist()

    G = nx.Graph()

    G.add_nodes_from(nodes)

    if ipc_matrix.shape[1] == 0:

        return G

    similarity = cosine_similarity(

        ipc_matrix.to_numpy(dtype=float)

    )

    similarity = np.clip(
        similarity, 0, 1
    )

    np.fill_diagonal(similarity, 0)

    for i, node_i in enumerate(nodes):

        candidates = [

            j for j in range(len(nodes))

            if i != j and similarity[i, j] > 0

        ]

        candidates.sort(

            key=lambda j: (

                -similarity[i, j],

                nodes[j]

            )

        )

        for j in candidates[:TOP_K]:

            w = float(similarity[i, j])

            G.add_edge(

                node_i,

                nodes[j],

                weight=w,

                distance=1 / max(w, 1e-12)

            )

    return G


def detect_communities(G):

    if G.number_of_edges() > 0:

        communities = nx.community.louvain_communities(

            G,

            weight="weight",

            resolution=RESOLUTION,

            seed=RANDOM_STATE

        )

    else:

        communities = [{n} for n in G]

    communities = sorted(

        communities,

        key=lambda c: (-len(c), min(c))

    )

    community_of = {}

    community_size = {}

    for cid, members in enumerate(
        communities, 1
    ):

        community_size[cid] = len(members)

        for node in members:

            community_of[node] = cid

    return community_of, community_size


def calculate_ipc_attributes(values):

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[values > 0]

    if len(values) == 0:

        return 0, np.nan, np.nan

    p = values / values.sum()

    return (

        len(values),

        float(entropy(p)),

        float(np.sum(p ** 2))

    )


def restore_graph(nodes, edges):

    G = nx.Graph()

    G.add_nodes_from(
        nodes["topic_id"].astype(int)
    )

    for row in edges.itertuples(index=False):

        weight = float(row.weight)

        G.add_edge(

            int(row.source),

            int(row.target),

            weight=weight,

            distance=1 / max(weight, 1e-12)

        )

    return G


# ============================================================
# 11. Calculate dynamic node features
# ============================================================

def build_snapshot(
    window_data,
    history_data,
    industry,
    year
):

    ipc_matrix = build_ipc_matrix(
        window_data
    )

    G = build_topk_graph(ipc_matrix)

    community_of, community_sizes = (
        detect_communities(G)
    )

    degree = dict(G.degree())

    strength = dict(
        G.degree(weight="weight")
    )

    clustering = nx.clustering(

        G,

        weight="weight"

    )

    if G.number_of_edges() > 0:

        pagerank = nx.pagerank(

            G,

            weight="weight",

            max_iter=2000

        )

        if COMPUTE_BETWEENNESS:

            betweenness = nx.betweenness_centrality(

                G,

                weight="distance",

                normalized=True

            )

        else:

            betweenness = dict.fromkeys(
                G,
                np.nan
            )

    else:

        pagerank = dict.fromkeys(
            G,
            1 / len(G)
        )

        betweenness = dict.fromkeys(

            G,

            0.0 if COMPUTE_BETWEENNESS else np.nan

        )

    window_groups = {

        n: group

        for n, group in window_data.groupby(
            "topic_id"
        )

    }

    history_groups = {

        n: group

        for n, group in history_data.groupby(
            "topic_id"
        )

    }

    node_rows = []

    for node in sorted(G.nodes()):

        current = window_groups[node]

        history = history_groups[node]

        current_year = history.loc[
            history["year"].eq(year)
        ]

        previous_year = history.loc[
            history["year"].eq(year - 1)
        ]

        # ---------------- Technology scale ----------------

        patent_count = current[
            "patent_id"
        ].nunique()

        annual_count = current_year[
            "patent_id"
        ].nunique()

        previous_count = previous_year[
            "patent_id"
        ].nunique()

        cumulative_count = history[
            "patent_id"
        ].nunique()

        # ---------------- Technology growth ----------------

        growth_rate = (

            (annual_count - previous_count)

            / previous_count

            if previous_count > 0

            else np.nan

        )

        technology_age = (

            year - history["year"].min() + 1

        )

        # ---------------- IPC knowledge structure ----------------

        ipc_count, ipc_entropy, ipc_hhi = (

            calculate_ipc_attributes(

                ipc_matrix.loc[node].values

            )

        )

        # ---------------- Innovation actors ----------------

        applicants = set(

            union_lists(current["applicant"])

        )

        current_applicants = set(

            union_lists(current_year["applicant"])

        )

        previous_applicants = set(

            union_lists(

                history.loc[

                    history["year"].lt(year),

                    "applicant"

                ]

            )

        )

        applicant_count = (

            len(applicants)

            if applicants

            else np.nan

        )

        if current_year.empty:

            new_applicant_count = (

                0 if applicants else np.nan

            )

        elif not current_applicants:

            new_applicant_count = np.nan

        elif not history.loc[
            history["year"].lt(year)
        ].empty and not previous_applicants:

            new_applicant_count = np.nan

        else:

            new_applicant_count = len(

                current_applicants

                - previous_applicants

            )

        # ---------------- Community structure ----------------

        community_strength = defaultdict(float)

        for neighbor, attrs in G[node].items():

            cid = community_of[neighbor]

            community_strength[cid] += attrs["weight"]

        total_strength = sum(
            community_strength.values()
        )

        if total_strength > 0:

            participation = 1 - sum(

                (value / total_strength) ** 2

                for value in community_strength.values()

            )

            cross_ratio = 1 - (

                community_strength.get(

                    community_of[node],

                    0

                ) / total_strength

            )

        else:

            participation = 0.0

            cross_ratio = 0.0

        node_rows.append({

            "industry": industry,

            "year": year,

            "window_start":

                year - WINDOW_SIZE + 1,

            "window_end": year,

            "topic_id": int(node),

            "topic_name": id_to_topic[node],

            "Patent_count": patent_count,

            "Annual_count": annual_count,

            "Cumulative_count": cumulative_count,

            "Growth_rate": growth_rate,

            "Zero_base": int(previous_count == 0),

            "Technology_age": technology_age,

            "IPC_count": ipc_count,

            "IPC_entropy": ipc_entropy,

            "IPC_HHI": ipc_hhi,

            "Applicant_count": applicant_count,

            "New_applicant_count": new_applicant_count,

            "Degree": degree[node],

            "Strength": strength[node],

            "PageRank": pagerank[node],

            "Betweenness": betweenness[node],

            "Clustering": clustering[node],

            "Community_id": community_of[node],

            "Community_size":

                community_sizes[community_of[node]],

            "Participation":

                float(np.clip(participation, 0, 1)),

            "Cross_community_ratio":

                float(np.clip(cross_ratio, 0, 1))

        })

    node_df = pd.DataFrame(node_rows)

    edge_rows = []

    for u, v, attrs in G.edges(data=True):

        u, v = sorted([int(u), int(v)])

        edge_rows.append({

            "industry": industry,

            "year": year,

            "window_start":

                year - WINDOW_SIZE + 1,

            "window_end": year,

            "source": u,

            "target": v,

            "weight": attrs["weight"]

        })

    edge_df = pd.DataFrame(

        edge_rows,

        columns=EDGE_COLUMNS

    )

    return node_df, edge_df


# ============================================================
# 12. Compute only missing dynamic networks
# ============================================================

print('\n[Step 5] Construct or reuse dynamic networks')

snapshots = {}

all_nodes = []

all_edges = []

network_summary_rows = []

snapshot_reuse_rows = []

for industry in INDUSTRIES:

    industry_data = patent.loc[

        patent["industry"].eq(industry)

    ].copy()

    if industry_data.empty:

        print(f"{industry}: no patent data")

        continue

    print(f"\nProcessing industry: {industry}")

    for year in tqdm(

        range(START_YEAR, MAX_YEAR + 1),

        desc=industry

    ):

        window_data = industry_data.loc[

            industry_data["year"].between(

                year - WINDOW_SIZE + 1,

                year

            )

        ].copy()

        history_data = industry_data.loc[

            industry_data["year"].le(year)

        ].copy()

        if window_data.empty:

            continue

        expected_nodes = set(

            window_data["topic_id"].unique()

        )

        cache_file = (

            NETWORK_CACHE

            / f"{industry}_{year}_network.pkl"

        )

        node_df = None

        edge_df = None

        status = None

        source = None

        # --------------------------------------------
        # A. Check current cache
        # --------------------------------------------

        if cache_file.exists() and not FORCE_REBUILD:

            try:

                saved = joblib.load(cache_file)

                valid, message = validate_snapshot(

                    saved["nodes"],

                    saved["edges"],

                    industry,

                    year,

                    expected_nodes

                )

                if valid:

                    node_df = saved["nodes"]

                    edge_df = saved["edges"]

                    status = '\u590d\u7528\u7f13\u5b58'

                    source = cache_file

            except Exception as e:

                print('Cache error: ', e)

        # --------------------------------------------
        # B. Check existing dynamic data
        # --------------------------------------------

        if node_df is None:

            for old in old_networks:

                old_nodes = old["nodes"].loc[

                    old["nodes"]["industry"].eq(industry)

                    & old["nodes"]["year"].eq(year)

                ].copy()

                old_edges = old["edges"].loc[

                    old["edges"]["industry"].eq(industry)

                    & old["edges"]["year"].eq(year)

                ].copy()

                valid, message = validate_snapshot(

                    old_nodes,

                    old_edges,

                    industry,

                    year,

                    expected_nodes

                )

                if valid:

                    node_df = old_nodes

                    edge_df = old_edges

                    status = '\u590d\u7528\u5df2\u6709\u52a8\u6001\u7f51\u7edc'

                    source = old["path"]

                    break

        # --------------------------------------------
        # C. Compute if missing
        # --------------------------------------------

        if node_df is None:

            node_df, edge_df = build_snapshot(

                window_data,

                history_data,

                industry,

                year

            )

            status = '\u8865\u5145\u8ba1\u7b97'

            source = INPUT_FILE

        # Standardize edge fields

        edge_df["window_start"] = (
            year - WINDOW_SIZE + 1
        )

        edge_df["window_end"] = year

        edge_df = edge_df[EDGE_COLUMNS].copy()

        node_df = node_df.sort_values(
            "topic_id"
        ).reset_index(drop=True)

        edge_df = edge_df.sort_values(
            ["source", "target"]
        ).reset_index(drop=True)

        valid, message = validate_snapshot(

            node_df,

            edge_df,

            industry,

            year,

            expected_nodes

        )

        if not valid:

            raise ValueError(

                f"{industry}-{year}\uff1a{message}"

            )

        # --------------------------------------------
        # D. Save cache
        # --------------------------------------------

        if status != '\u590d\u7528\u7f13\u5b58':

            atomic_dump({

                "nodes": node_df,

                "edges": edge_df

            }, cache_file)

        # --------------------------------------------
        # E. Restore network
        # --------------------------------------------

        G = restore_graph(
            node_df,
            edge_df
        )

        snapshots[(industry, year)] = {

            "nodes": node_df,

            "edges": edge_df,

            "graph": G

        }

        all_nodes.append(node_df)

        all_edges.append(edge_df)

        snapshot_reuse_rows.append({

            "industry": industry,

            "year": year,

            "status": status,

            "source": str(source),

            "node_count": len(node_df),

            "edge_count": len(edge_df)

        })

        # --------------------------------------------
        # F. Export adjacency matrix
        # --------------------------------------------

        if EXPORT_ADJACENCY:

            adj_path = (

                ADJ_DIR

                / f"{industry}_{year}_adjacency.csv"

            )

            # Adjacency export is a low-cost format conversion

            adjacency = nx.to_pandas_adjacency(

                G,

                nodelist=sorted(G.nodes()),

                weight="weight"

            )

            adjacency.index.name = "topic_id"

            adjacency.to_csv(

                adj_path,

                encoding="utf-8-sig"

            )

        # --------------------------------------------
        # G. Network structural features
        # --------------------------------------------

        communities = [

            set(group["topic_id"])

            for _, group in node_df.groupby(
                "Community_id"
            )

        ]

        modularity = (

            nx.community.modularity(

                G,

                communities,

                weight="weight",

                resolution=RESOLUTION

            )

            if G.number_of_edges() > 0

            else np.nan

        )

        network_summary_rows.append({

            "industry": industry,

            "year": year,

            "node_count": G.number_of_nodes(),

            "edge_count": G.number_of_edges(),

            "density": nx.density(G),

            "average_degree":

                2 * G.number_of_edges() / len(G),

            "community_count": len(communities),

            "modularity": modularity,

            "connected_components":

                nx.number_connected_components(G)

        })


if not all_nodes:

    raise ValueError('No valid dynamic networks generated')

dynamic_nodes = pd.concat(

    all_nodes,

    ignore_index=True

)

dynamic_edges = pd.concat(

    all_edges,

    ignore_index=True

)

network_summary = pd.DataFrame(
    network_summary_rows
)

snapshot_reuse = pd.DataFrame(
    snapshot_reuse_rows
)

save_csv(

    dynamic_nodes,

    RESULT_DIR / "Dynamic_nodes.csv"

)

save_csv(

    dynamic_edges,

    RESULT_DIR / "Dynamic_edges.csv"

)

save_csv(

    network_summary,

    RESULT_DIR / "Dynamic_network_summary.csv"

)

save_csv(

    snapshot_reuse,

    RESULT_DIR / "Snapshot_reuse_log.csv"

)

print('\nDynamic network processing complete')

print('Snapshots: ', len(snapshots))

print(snapshot_reuse["status"].value_counts())


# ============================================================
# 13. Build convergence label cache configuration
# ============================================================

print('\n[Step 6] Prepare technology convergence prediction labels')

LABEL_CONFIG = {

    "schema_version": "fusion_labels_v3",

    "network_key": NETWORK_KEY,

    "node_hash": dataframe_hash(

        dynamic_nodes[

            ["industry", "year", "topic_id"]

        ]

    ),

    "edge_hash": dataframe_hash(

        dynamic_edges[

            ["industry", "year",
             "source", "target", "weight"]

        ]

    ),

    "label_mode": LABEL_MODE,

    "forecast_horizon": HORIZON,

    "complete_through": COMPLETE_THROUGH,

    "train_label_end": TRAIN_LABEL_END,

    "validation_year": VALIDATION_YEAR,

    "test_year": TEST_YEAR

}

LABEL_KEY = object_hash(
    LABEL_CONFIG
)[:20]

LABEL_CACHE = CACHE_DIR / LABEL_KEY

LABEL_CACHE.mkdir(exist_ok=True)

LABEL_FILE = LABEL_CACHE / "Fusion_labels.pkl"

EVENT_FILE = LABEL_CACHE / "Fusion_events.pkl"

LABEL_COLUMNS = [

    "industry",

    "year",

    "source",

    "target",

    "pair_id",

    "forecast_start",

    "forecast_end",

    "split",

    "label_type",

    "label",

    "label_observed",

    "future_event_count"

]


def validate_labels(labels):

    if not set(LABEL_COLUMNS).issubset(
        labels.columns
    ):

        return False

    if labels.empty:

        return False

    if labels.duplicated([

        "industry", "year", "source", "target"

    ]).any():

        return False

    if not labels["label_type"].eq(
        LABEL_MODE
    ).all():

        return False

    if not labels["forecast_start"].eq(

        labels["year"] + 1

    ).all():

        return False

    if not labels["forecast_end"].eq(

        labels["year"] + HORIZON

    ).all():

        return False

    if not labels["split"].eq(

        labels["year"].map(assign_split)

    ).all():

        return False

    if not labels["label_observed"].isin(
        [0, 1]
    ).all():

        return False

    observed = labels["label_observed"].eq(1)

    if not labels.loc[
        observed, "label"
    ].isin([0, 1]).all():

        return False

    if labels.loc[
        ~observed, "label"
    ].notna().any():

        return False

    if labels.loc[
        observed, "forecast_end"
    ].gt(COMPLETE_THROUGH).any():

        return False

    if not (labels["source"] < labels["target"]).all():

        return False

    for key, group in labels.groupby(
        ["industry", "year"]
    ):

        if key not in snapshots:

            return False

        nodes = set(
            snapshots[key]["graph"].nodes()
        )

        if not set(group["source"]).issubset(nodes):

            return False

        if not set(group["target"]).issubset(nodes):

            return False

    return True


fusion_labels = None

fusion_events = None


# ============================================================
# 14. Reuse existing convergence labels
# ============================================================

# ---------------- A. Current cache ----------------

if (

    LABEL_FILE.exists()

    and EVENT_FILE.exists()

    and not FORCE_REBUILD

):

    try:

        old_labels = joblib.load(LABEL_FILE)

        old_events = joblib.load(EVENT_FILE)

        if validate_labels(old_labels):

            fusion_labels = old_labels

            fusion_events = old_events

            print('[Reuse] Existing convergence label cache')

            log_reuse(

                '\u878d\u5408\u6807\u7b7e',

                '\u590d\u7528\u7f13\u5b58',

                LABEL_FILE

            )

    except Exception as e:

        print('Failed to read label cache: ', e)


# ---------------- B. Existing CSV ----------------

if fusion_labels is None and not FORCE_REBUILD:

    for path in existing_files.get(
        '\u878d\u5408\u6807\u7b7e', []
    ):

        if path.suffix.lower() != ".csv":

            continue

        old_config = read_json(

            path.parent / "Feature_config.json"

        )

        # Prediction label definitions are particularly important:
        # Reuse only when label fingerprints match exactly

        if old_config.get("label_key") != LABEL_KEY:

            continue

        event_path = (

            path.parent / "Observed_fusion_events.csv"

        )

        if not event_path.is_file():

            continue

        try:

            old_labels = read_csv_auto(path)

            old_events = read_csv_auto(event_path)

            if validate_labels(old_labels):

                fusion_labels = old_labels

                fusion_events = old_events

                print('[Reuse] Existing convergence label CSV')

                log_reuse(

                    '\u878d\u5408\u6807\u7b7e',

                    '\u590d\u7528\u5df2\u6709CSV',

                    path

                )

                break

        except Exception as e:

            print('Failed to read legacy labels: ', e)


# ============================================================
# 15. Compute technology convergence events and labels if missing
# ============================================================

if fusion_labels is None:

    annual_events = defaultdict(

        lambda: defaultdict(int)

    )

    first_event_year = {}

    # --------------------------------------------------------
    # 15.1 Patent multi-topic co-occurrence
    # --------------------------------------------------------

    if LABEL_MODE == "cooccurrence":

        grouped_patents = (

            patent.groupby(

                ["industry", "year", "patent_id"]

            )["topic_id"]

            .agg(lambda x: sorted(set(x)))

        )

        multi_topic_count = 0

        for (

            industry,
            year,
            patent_id

        ), topics in tqdm(

            grouped_patents.items(),

            total=len(grouped_patents),

            desc='Identify patent technology co-occurrence'

        ):

            if len(topics) < 2:

                continue

            multi_topic_count += 1

            for i, j in combinations(topics, 2):

                i, j = sorted([int(i), int(j)])

                annual_events[

                    (industry, year)

                ][(i, j)] += 1

                key = (industry, i, j)

                first_event_year[key] = min(

                    first_event_year.get(key, year),

                    year

                )

        print(

            'Multi-topic patent-industry records: ',

            multi_topic_count

        )

        print(

            'Multi-topic record share: ',

            multi_topic_count / len(grouped_patents)

        )

        print(

            'Historical co-occurring technology pairs: ',

            len(first_event_year)

        )

        if not first_event_year:

            raise ValueError(

                'No multi-topic patent co-occurrence events exist.\n'

                'Cannot construct first technology convergence labels.\n'

                'Check whether patents have multiple topic assignments.\n'

                'To predict only new IPC technology associations, '

                'set LABEL_MODE to new_link.'

            )

    # --------------------------------------------------------
    # 15.2 First observed IPC network edges
    # --------------------------------------------------------

    elif LABEL_MODE == "new_link":

        for (industry, year), snapshot in sorted(

            snapshots.items()

        ):

            for i, j in snapshot["graph"].edges():

                i, j = sorted([int(i), int(j)])

                annual_events[

                    (industry, year)

                ][(i, j)] = 1

                key = (industry, i, j)

                first_event_year[key] = min(

                    first_event_year.get(key, year),

                    year

                )

    # --------------------------------------------------------
    # 15.3 Historical event table
    # --------------------------------------------------------

    event_rows = []

    for (industry, year), pairs in annual_events.items():

        for (i, j), count in pairs.items():

            event_rows.append({

                "industry": industry,

                "year": year,

                "source": i,

                "target": j,

                "event_count": count

            })

    fusion_events = pd.DataFrame(

        event_rows,

        columns=[

            "industry",

            "year",

            "source",

            "target",

            "event_count"

        ]

    )

    # --------------------------------------------------------
    # 15.4 Generate candidate technology pairs
    # --------------------------------------------------------

    label_rows = []

    for (industry, year), snapshot in tqdm(

        sorted(snapshots.items()),

        desc='Generate future convergence labels'

    ):

        nodes = sorted(
            snapshot["graph"].nodes()
        )

        forecast_start = year + 1

        forecast_end = year + HORIZON

        # Generate binary labels only for complete prediction windows

        observed = (

            forecast_end <= COMPLETE_THROUGH

            and forecast_end <= MAX_YEAR

        )

        if LABEL_MODE == "new_link" and observed:

            observed = all(

                (industry, t) in snapshots

                for t in range(

                    forecast_start,

                    forecast_end + 1

                )

            )

        for i, j in combinations(nodes, 2):

            first_year = first_event_year.get(

                (industry, i, j)

            )

            # Exclude technology pairs with previously observed convergence

            if first_year is not None and first_year <= year:

                continue

            if observed:

                future_count = sum(

                    annual_events.get(

                        (industry, t),

                        {}

                    ).get((i, j), 0)

                    for t in range(

                        forecast_start,

                        forecast_end + 1

                    )

                )

                label = int(future_count > 0)

            else:

                future_count = np.nan

                label = np.nan

            label_rows.append({

                "industry": industry,

                "year": year,

                "source": i,

                "target": j,

                "pair_id": f"{industry}_{i}_{j}",

                "forecast_start": forecast_start,

                "forecast_end": forecast_end,

                "split": assign_split(year),

                "label_type": LABEL_MODE,

                "label": label,

                "label_observed": int(observed),

                "future_event_count": future_count

            })

    fusion_labels = pd.DataFrame(

        label_rows,

        columns=LABEL_COLUMNS

    )

    if not validate_labels(fusion_labels):

        raise ValueError('Convergence label validation failed')

    atomic_dump(
        fusion_labels,
        LABEL_FILE
    )

    atomic_dump(
        fusion_events,
        EVENT_FILE
    )

    log_reuse(

        '\u878d\u5408\u6807\u7b7e',

        '\u91cd\u65b0\u8ba1\u7b97',

        INPUT_FILE,

        LABEL_MODE

    )


save_csv(

    fusion_labels,

    RESULT_DIR / "Fusion_labels.csv"

)

save_csv(

    fusion_events,

    RESULT_DIR / "Observed_fusion_events.csv"

)

print('\nConvergence label generation complete')

print('Candidate technology pairs: ', len(fusion_labels))

print(

    fusion_labels.groupby(

        ["split", "label"],

        dropna=False

    ).size()

)


# ============================================================
# 16. Node feature preprocessing
# ============================================================

print('\n[Step 7] Node feature preprocessing')

train_nodes = dynamic_nodes.loc[

    dynamic_nodes["year"].le(TRAIN_FEATURE_END)

].copy()

if train_nodes.empty:

    raise ValueError('No valid nodes in the training period')

available_features = [

    col for col in NODE_FEATURES

    if train_nodes[col].replace(

        [np.inf, -np.inf],

        np.nan

    ).notna().any()

]

available_log_features = [

    col for col in LOG_FEATURES

    if col in available_features

]

if not available_features:

    raise ValueError('No available node features')


def raw_feature_matrix(data):

    X = data[available_features].copy()

    X = X.replace(

        [np.inf, -np.inf],

        np.nan

    )

    for col in available_log_features:

        X[col] = np.log1p(

            X[col].clip(lower=0)

        )

    return X


PREPROCESS_CONFIG = {

    "network_key": NETWORK_KEY,

    "train_feature_end": TRAIN_FEATURE_END,

    "features": available_features,

    "log_features": available_log_features,

    "train_data_hash": dataframe_hash(

        train_nodes[

            ["industry", "year", "topic_id"]

            + available_features

        ]

    )

}

PREPROCESS_KEY = object_hash(
    PREPROCESS_CONFIG
)[:20]

PREPROCESS_FILE = (

    CACHE_DIR

    / f"preprocessor_{PREPROCESS_KEY}.pkl"

)

if PREPROCESS_FILE.exists() and not FORCE_REBUILD:

    preprocess = joblib.load(
        PREPROCESS_FILE
    )

    imputer = preprocess["imputer"]

    scaler = preprocess["scaler"]

    print('[Reuse] Node preprocessor')

    log_reuse(

        '\u8282\u70b9\u9884\u5904\u7406\u5668',

        '\u590d\u7528\u7f13\u5b58',

        PREPROCESS_FILE

    )

else:

    imputer = SimpleImputer(
        strategy="median"
    )

    scaler = StandardScaler()

    X_train = raw_feature_matrix(
        train_nodes
    )

    X_train = imputer.fit_transform(
        X_train
    )

    scaler.fit(X_train)

    atomic_dump({

        "imputer": imputer,

        "scaler": scaler,

        "config": PREPROCESS_CONFIG

    }, PREPROCESS_FILE)

    log_reuse(

        '\u8282\u70b9\u9884\u5904\u7406\u5668',

        '\u91cd\u65b0\u8ba1\u7b97'

    )

joblib.dump(

    imputer,

    RESULT_DIR / "Node_imputer.pkl"

)

joblib.dump(

    scaler,

    RESULT_DIR / "Node_scaler.pkl"

)

feature_config = {

    **NETWORK_CONFIG,

    **LABEL_CONFIG,

    "network_key": NETWORK_KEY,

    "label_key": LABEL_KEY,

    "preprocess_key": PREPROCESS_KEY,

    "node_features": available_features,

    "log_features": available_log_features,

    "train_feature_end": TRAIN_FEATURE_END

}

with open(

    RESULT_DIR / "Feature_config.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump(

        feature_config,

        f,

        ensure_ascii=False,

        indent=4

    )

print('Final node feature count: ', len(available_features))

print(available_features)


# ============================================================
# 17. Generate EvolveGCN NPZ snapshots
# ============================================================

print('\n[Step 8] Export EvolveGCN dynamic network snapshots')

label_groups = {

    key: group.copy()

    for key, group in fusion_labels.groupby(

        ["industry", "year"]

    )

}

manifest_rows = []

SNAPSHOT_KEY = object_hash({

    "network_key": NETWORK_KEY,

    "label_key": LABEL_KEY,

    "preprocess_key": PREPROCESS_KEY,

    "node_data_hash": dataframe_hash(dynamic_nodes)

})[:20]


def validate_npz(path, expected_key):

    try:

        with np.load(

            path,

            allow_pickle=False

        ) as data:

            required = {

                "x",

                "node_ids",

                "edge_index",

                "edge_weight",

                "edge_label_index",

                "edge_label",

                "label_mask",

                "feature_names",

                "snapshot_key",

                "year",

                "industry",

                "split"

            }

            if not required.issubset(data.files):

                return False

            if str(
                data["snapshot_key"].item()
            ) != expected_key:

                return False

            X = data["x"]

            nodes = data["node_ids"]

            edges = data["edge_index"]

            weights = data["edge_weight"]

            pairs = data["edge_label_index"]

            labels = data["edge_label"]

            mask = data["label_mask"]

            if X.shape != (

                len(nodes),

                len(available_features)

            ):

                return False

            if not np.isfinite(X).all():

                return False

            if len(np.unique(nodes)) != len(nodes):

                return False

            if edges.ndim != 2 or edges.shape[0] != 2:

                return False

            if pairs.ndim != 2 or pairs.shape[0] != 2:

                return False

            if edges.shape[1] != len(weights):

                return False

            if pairs.shape[1] != len(labels):

                return False

            if len(labels) != len(mask):

                return False

            if not np.isin(labels, [-1, 0, 1]).all():

                return False

            if not np.isin(labels[mask], [0, 1]).all():

                return False

            if not np.isfinite(weights).all():

                return False

            if not (
                (weights > 0) & (weights <= 1 + 1e-8)
            ).all():

                return False

            for array in [edges, pairs]:

                if array.size:

                    if array.min() < 0:

                        return False

                    if array.max() >= len(nodes):

                        return False

        return True

    except Exception:

        return False


for (industry, year), snapshot in tqdm(

    sorted(snapshots.items()),

    desc='EvolveGCN data conversion'

):

    node_df = (

        snapshot["nodes"]

        .sort_values("topic_id")

        .reset_index(drop=True)

    )

    G = snapshot["graph"]

    filename = f"{industry}_{year}.npz"

    graph_path = GRAPH_DIR / filename

    # ---------------- Reuse existing snapshots ----------------

    if (

        graph_path.exists()

        and not FORCE_REBUILD

        and validate_npz(

            graph_path,

            SNAPSHOT_KEY

        )

    ):

        with np.load(

            graph_path,

            allow_pickle=False

        ) as data:

            edge_label = data["edge_label"]

            label_mask = data["label_mask"]

            manifest_rows.append({

                "industry": industry,

                "year": year,

                "filename": filename,

                "split": assign_split(year),

                "node_count": len(data["node_ids"]),

                "edge_count":

                    data["edge_index"].shape[1] // 2,

                "feature_count": data["x"].shape[1],

                "candidate_count": len(edge_label),

                "positive_count":

                    int(np.sum(edge_label == 1)),

                "negative_count":

                    int(np.sum(edge_label == 0)),

                "unknown_count":

                    int(np.sum(edge_label == -1)),

                "supervised_count":

                    int(np.sum(label_mask)),

                "status": '\u590d\u7528\u5df2\u6709NPZ'

            })

        continue

    # ---------------- Global node IDs ----------------

    node_ids = node_df["topic_id"].to_numpy(

        dtype=np.int64

    )

    local_index = {

        int(node): idx

        for idx, node in enumerate(node_ids)

    }

    # ---------------- Node feature matrix X ----------------

    X = raw_feature_matrix(node_df)

    X = imputer.transform(X)

    X = scaler.transform(X).astype(np.float32)

    # ---------------- Dynamic network edges ----------------

    edge_list = []

    edge_weights = []

    for u, v, attrs in G.edges(data=True):

        i = local_index[int(u)]

        j = local_index[int(v)]

        weight = float(attrs["weight"])

        # Convert undirected edges to bidirectional edges

        edge_list.extend([

            [i, j],

            [j, i]

        ])

        edge_weights.extend([weight, weight])

    edge_index = make_edge_array(edge_list)

    edge_weight = np.asarray(

        edge_weights,

        dtype=np.float32

    )

    # ---------------- Candidate technology pairs for prediction ----------------

    pair_indices = []

    labels = []

    masks = []

    group = label_groups.get(
        (industry, year)
    )

    if group is not None:

        group = group.sort_values(
            ["source", "target"]
        )

        for row in group.itertuples(index=False):

            u = local_index[int(row.source)]

            v = local_index[int(row.target)]

            pair_indices.append([u, v])

            # -1 indicates unknown labels

            label = (

                int(row.label)

                if pd.notna(row.label)

                else -1

            )

            labels.append(label)

            masks.append(

                bool(

                    row.label_observed == 1

                    and row.split in {

                        "train",

                        "validation",

                        "test"

                    }

                )

            )

    edge_label_index = make_edge_array(
        pair_indices
    )

    edge_label = np.asarray(

        labels,

        dtype=np.int64

    )

    label_mask = np.asarray(

        masks,

        dtype=bool

    )

    # ---------------- Save NPZ ----------------

    temp_path = graph_path.with_name(

        graph_path.stem + ".tmp.npz"

    )

    np.savez_compressed(

        temp_path,

        x=X,

        node_ids=node_ids,

        edge_index=edge_index,

        edge_weight=edge_weight,

        edge_label_index=edge_label_index,

        edge_label=edge_label,

        label_mask=label_mask,

        feature_names=np.asarray(

            available_features,

            dtype=str

        ),

        year=np.asarray(year),

        industry=np.asarray(industry),

        split=np.asarray(assign_split(year)),

        snapshot_key=np.asarray(SNAPSHOT_KEY)

    )

    os.replace(temp_path, graph_path)

    if not validate_npz(

        graph_path,

        SNAPSHOT_KEY

    ):

        raise ValueError(

            f"NPZ snapshot validation failed: {filename}"

        )

    manifest_rows.append({

        "industry": industry,

        "year": year,

        "filename": filename,

        "split": assign_split(year),

        "node_count": len(node_ids),

        "edge_count": G.number_of_edges(),

        "feature_count": X.shape[1],

        "candidate_count": len(edge_label),

        "positive_count":

            int(np.sum(edge_label == 1)),

        "negative_count":

            int(np.sum(edge_label == 0)),

        "unknown_count":

            int(np.sum(edge_label == -1)),

        "supervised_count":

            int(np.sum(label_mask)),

        "status": '\u751f\u6210NPZ'

    })


manifest = pd.DataFrame(manifest_rows)

save_csv(

    manifest,

    RESULT_DIR / "Snapshot_manifest.csv"

)

print('\nNPZ snapshots: ', len(manifest))

print(manifest["status"].value_counts())


# ============================================================
# 18. Positive and negative sample statistics
# ============================================================

print('\n[Step 9] Data quality checks')

observed = fusion_labels.loc[

    fusion_labels["label_observed"].eq(1)

    & fusion_labels["split"].isin([

        "train",

        "validation",

        "test"

    ])

].copy()

label_summary = (

    observed.groupby(

        ["industry", "split"]

    )["label"]

    .agg(

        sample_count="count",

        positive_count="sum",

        positive_rate="mean"

    )

    .reset_index()

)

label_summary["negative_count"] = (

    label_summary["sample_count"]

    - label_summary["positive_count"]

)

save_csv(

    label_summary,

    RESULT_DIR / "Label_summary.csv"

)

print('\nLabel statistics by dataset: ')

for split in ["train", "validation", "test"]:

    subset = observed.loc[

        observed["split"].eq(split)

    ]

    print("\n", split)

    print(subset["label"].value_counts())

    if subset["label"].nunique() < 2:

        print(

            'Warning: dataset lacks positive or negative samples'

        )


# ============================================================
# 19. Node feature quality checks
# ============================================================

feature_quality = pd.DataFrame({

    "feature": NODE_FEATURES,

    "used_in_model": [

        col in available_features

        for col in NODE_FEATURES

    ],

    "missing_rate": [

        dynamic_nodes[col].isna().mean()

        for col in NODE_FEATURES

    ],

    "unique_count": [

        dynamic_nodes[col].nunique()

        for col in NODE_FEATURES

    ],

    "mean": [

        dynamic_nodes[col].mean()

        for col in NODE_FEATURES

    ],

    "std": [

        dynamic_nodes[col].std()

        for col in NODE_FEATURES

    ]

})

feature_quality = feature_quality.sort_values(

    "missing_rate",

    ascending=False

)

save_csv(

    feature_quality,

    RESULT_DIR / "Feature_quality_summary.csv"

)


# ============================================================
# 20. Dynamic network temporal continuity checks
# ============================================================

continuity_rows = []

expected_years = set(

    range(START_YEAR, MAX_YEAR + 1)

)

for industry in INDUSTRIES:

    actual_years = set(

        manifest.loc[

            manifest["industry"].eq(industry),

            "year"

        ]

    )

    missing_years = sorted(

        expected_years - actual_years

    )

    continuity_rows.append({

        "industry": industry,

        "expected_snapshots": len(expected_years),

        "actual_snapshots": len(actual_years),

        "missing_years": ";".join(

            map(str, missing_years)

        ),

        "complete": int(not missing_years)

    })

    print(

        industry,

        'Missing snapshot years: ',

        missing_years

    )

continuity = pd.DataFrame(
    continuity_rows
)

save_csv(

    continuity,

    RESULT_DIR / "Temporal_continuity.csv"

)


# ============================================================
# 21. Patent annual coverage checks
# ============================================================

annual_patent_summary = (

    patent.groupby(

        ["industry", "year"]

    )["patent_id"]

    .nunique()

    .rename("patent_count")

    .reset_index()

)

save_csv(

    annual_patent_summary,

    RESULT_DIR / "Annual_patent_summary.csv"

)


# ============================================================
# 22. Save all data reuse records
# ============================================================

reuse_df = pd.DataFrame(

    reuse_log,

    columns=[

        '\u6570\u636e\u7c7b\u522b',

        '\u5904\u7406\u65b9\u5f0f',

        '\u6570\u636e\u6765\u6e90',

        '\u8bf4\u660e'

    ]

)

save_csv(

    reuse_df,

    RESULT_DIR / "Data_reuse_log.csv"

)


# ============================================================
# 23. Validate all NPZ data
# ============================================================

print('\nValidate all EvolveGCN network snapshots')

for row in tqdm(

    manifest.itertuples(index=False),

    total=len(manifest),

    desc='NPZ format validation'

):

    path = GRAPH_DIR / row.filename

    if not validate_npz(

        path,

        SNAPSHOT_KEY

    ):

        raise ValueError(

            f"Invalid network snapshot format: {path}"

        )

assert not dynamic_nodes.duplicated([

    "industry", "year", "topic_id"

]).any()

assert not dynamic_edges.duplicated([

    "industry", "year", "source", "target"

]).any()

assert validate_labels(fusion_labels)

print('All data format checks passed')


# ============================================================
# 24. Load example snapshot
# ============================================================

if not manifest.empty:

    sample_path = (

        GRAPH_DIR

        / manifest.iloc[0]["filename"]

    )

    with np.load(

        sample_path,

        allow_pickle=False

    ) as sample:

        print('\nExample network snapshot: ', sample_path.name)

        print('Node features: ', sample["x"].shape)

        print('Node IDs: ', sample["node_ids"].shape)

        print('Network edges: ', sample["edge_index"].shape)

        print('Network edge weights: ', sample["edge_weight"].shape)

        print(

            'Prediction technology pairs: ',

            sample["edge_label_index"].shape

        )

        print('Convergence labels: ', sample["edge_label"].shape)

        print('Supervision mask: ', sample["label_mask"].shape)


# ============================================================
# 25. Final result summary
# ============================================================

print("\n" + "=" * 70)

print('EvolveGCN data preparation complete')

print("=" * 70)

print('Base patent data: ', len(patent))

print('Technology topics: ', patent["topic_id"].nunique())

print('Network snapshots: ', len(snapshots))

print('Dynamic node records: ', len(dynamic_nodes))

print('Dynamic network edges: ', len(dynamic_edges))

print('Candidate convergence pairs: ', len(fusion_labels))

print('Valid node features: ', len(available_features))

print('\nDynamic network reuse statistics: ')

print(snapshot_reuse["status"].value_counts())

print('\nNPZ file reuse statistics: ')

print(manifest["status"].value_counts())

print('\nOutput directory: ')

print(RESULT_DIR)

print('\nThis script prepares data only; EvolveGCN training is not performed.')
