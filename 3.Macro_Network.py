from pathlib import Path
import re
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties


# ===== 1. Paths =====

DATA_DIR = Path('F:\\\u8bba\u6587\\20261012\\\u4f4e\u78b3\u6280\u672f\\Patent\\\u6570\u636e')

NETWORK_DIR = DATA_DIR / "Output" / '\u7f51\u7edc'
MAPPING_FILE = DATA_DIR / '\u4e3b\u9898.xlsx'
OUTPUT_DIR = DATA_DIR / "Output" / '\u4e00\u7ea7\u4e3b\u9898\u7f51\u7edc'
ABBR_FILE = DATA_DIR /  "Output" /'\u4e3b\u9898\u8bc6\u522b\u548c\u805a\u7c7b\u7ed3\u679c.xlsx'
FONT_FILE = Path(
    r"D:\PycharmProjects\PythonProject\Times New Roman.ttf"
)


if not FONT_FILE.is_file():
    raise FileNotFoundError(f"Font not found: {FONT_FILE}")

font_manager.fontManager.addfont(str(FONT_FILE))

FONT = FontProperties(fname=str(FONT_FILE))
plt.rcParams["font.family"] = FONT.get_name()
INDUSTRIES = [
    '\u94a2\u94c1',
    '\u5efa\u6750',
    '\u6709\u8272',
    '\u5316\u5de5',
    '\u77f3\u5316',
    '\u7535\u529b',
    '\u7164\u70ad',
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ===== 2. Functions =====

def split_industries(value):
    if pd.isna(value):
        return []

    return list(dict.fromkeys(
        item.strip()
        for item in re.split(
            '[;\uff1b,\uff0c\u3001|\\n]+',
            str(value),
        )
        if item.strip()
    ))


def normalize_name(value):
    if pd.isna(value):
        return ""

    return re.sub(
        r"\s+",
        " ",
        str(value),
    ).strip()


def normalize_patent(value):
    if pd.isna(value):
        return ""

    return re.sub(
        r"\s+",
        "",
        str(value),
    ).upper()


def parse_parent(value):
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return None

    return (
        number
        if number >= 0
        else None
    )

def load_parent_abbreviations(file_path):
    """Find the primary topic ID and abbreviation columns in the workbook. Supports the original abbreviation column aliases and App."""
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Abbreviation file not found: {file_path}"
        )

    number_candidates = [
        '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
        '\u805a\u7c7b\u7f16\u53f7',
    ]

    abbreviation_candidates = [
        '\u4e00\u7ea7\u4e3b\u9898\u7b80\u79f0',
        '\u7b80\u79f0',
        "App",
    ]

    workbook = pd.ExcelFile(file_path)

    for sheet_name in workbook.sheet_names:
        frame = pd.read_excel(
            workbook,
            sheet_name=sheet_name,
            dtype=str,
        )

        frame.columns = (
            frame.columns
            .astype(str)
            .str.strip()
        )

        number_col = next(
            (
                col
                for col in number_candidates
                if col in frame.columns
            ),
            None,
        )

        abbreviation_col = next(
            (
                col
                for col in abbreviation_candidates
                if col in frame.columns
            ),
            None,
        )

        if number_col is None or abbreviation_col is None:
            continue

        lookup = frame[
            [number_col, abbreviation_col]
        ].copy()

        lookup[number_col] = pd.to_numeric(
            lookup[number_col],
            errors="coerce",
        )

        lookup[abbreviation_col] = (
            lookup[abbreviation_col]
            .astype("string")
            .str.strip()
        )

        lookup = lookup.dropna(
            subset=[
                number_col,
                abbreviation_col,
            ]
        )

        lookup = lookup.loc[
            lookup[abbreviation_col].ne("")
        ].copy()

        if lookup.empty:
            continue

        lookup[number_col] = (
            lookup[number_col].astype(int)
        )

        # Each ID must correspond to only one abbreviation.
        conflicts = (
            lookup.groupby(
                number_col
            )[abbreviation_col]
            .nunique()
        )

        if conflicts.gt(1).any():
            raise ValueError(
                f"Worksheet {sheet_name}: "
                'Multiple abbreviations for the same primary topic ID: '
                f"{conflicts[conflicts.gt(1)].to_dict()}"
            )

        result = (
            lookup.drop_duplicates(
                number_col
            )
            .set_index(
                number_col
            )[abbreviation_col]
            .to_dict()
        )

        print(
            f"Abbreviations from worksheet: {sheet_name}\uff1b"
            f"Loaded {len(result)} mappings"
        )

        return result

    raise ValueError(
        'No ID column found in the abbreviation file '
        '(primary topic ID/cluster ID) or abbreviation column '
        '(primary topic abbreviation/abbreviation/App).\n'
        f"Worksheets: {workbook.sheet_names}"
    )


PARENT_ABBR = load_parent_abbreviations(
    ABBR_FILE
)


def draw_industry_network(industry, graph, parent_nodes, output_dir):
    """White-background two-ring macro network; no arrowheads for undirected IPC links."""
    if graph.number_of_nodes() == 0:
        return
    palette = {
        '\u94a2\u94c1': "#CB6375", '\u5efa\u6750': "#EB99A7", '\u6709\u8272': "#B9DBAB",
        '\u5316\u5de5': "#F5B5B8", '\u77f3\u5316': "#F9DCA7", '\u7535\u529b': "#E3ECB2",
        '\u7164\u70ad': "#F4D6D3",
    }
    color = palette.get(industry, "#CB6375")
    font_path = Path(r"D:\PycharmProjects\PythonProject\Times New Roman.ttf")
    font = FontProperties(fname=str(font_path)) if font_path.is_file() else FontProperties(family="DejaVu Sans")
    strength = dict(graph.degree(weight="weight"))
    ordered = sorted(graph, key=lambda n: (-strength[n], n))
    inner_count = min(len(ordered), max(1, math.ceil(len(ordered) * 0.35)))
    inner, outer = ordered[:inner_count], ordered[inner_count:]
    pos = {}
    for group, radius, phase in ((inner, 0.53, math.pi / 2), (outer, 1.0, math.pi / 2)):
        for k, n in enumerate(group):
            theta = phase + 2 * math.pi * k / len(group)
            pos[n] = (radius * math.cos(theta), radius * math.sin(theta))
    top_count = max(1, math.ceil(len(ordered) * 0.10))
    top = set(ordered[:top_count]) if graph.number_of_edges() else set()
    by_parent = parent_nodes.set_index('\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7')
    fig, ax = plt.subplots(figsize=(14, 14), facecolor="white")
    ax.set_facecolor("white")
    edge_list = list(graph.edges(data=True))
    if edge_list:
        weights = np.array([float(d["weight"]) for _, _, d in edge_list])
        wmax = float(weights.max())
        nx.draw_networkx_edges(graph, pos, ax=ax, edgelist=[(u, v) for u, v, _ in edge_list],
                               edge_color=color, width=[3.0 + 2.7 * float(w) / wmax for w in weights], alpha=0.40)
        cutoff = float(np.quantile(weights, 0.90))
        strong = [(u, v, d) for u, v, d in edge_list if float(d["weight"]) >= cutoff]
        nx.draw_networkx_edges(graph, pos, ax=ax, edgelist=[(u, v) for u, v, _ in strong],
                               edge_color=color, width=[6.0 + 3.2 * float(d["weight"]) / wmax for _, _, d in strong],
                               alpha=1.0)
    rest = [n for n in graph if n not in top]
    if rest:
        nx.draw_networkx_nodes(graph, pos, ax=ax, nodelist=rest, node_size=560,
                               node_color="white", edgecolors="#C8CDD1", linewidths=0.9)
    if top:
        nx.draw_networkx_nodes(graph, pos, ax=ax, nodelist=sorted(top), node_size=700,
                               node_color="white", edgecolors=color, linewidths=2.0)
    missing_abbreviations = sorted(
        set(top) - set(PARENT_ABBR)
    )

    if missing_abbreviations:
        raise ValueError(
            'No abbreviations for these primary topic IDs: '
            f"{missing_abbreviations}"
        )

    nx.draw_networkx_labels(
        graph,
        pos,
        ax=ax,
        labels={
            node: PARENT_ABBR[node]
            for node in top
        },
        font_size=20,
        font_family=FONT.get_name(),
        font_weight="bold",
        font_color="#30343A",
    )
    for n in sorted(top):
        ids = str(by_parent.loc[n, '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7'])
        pieces = [x.strip() for x in ids.split('\uff1b') if x.strip() and x.strip().lower() != "nan"]
        if not pieces:
            continue
        text = ", ".join(pieces[:5]) + ("…" if len(pieces) > 5 else "")
        x, y = pos[n]
        ax.text(1.14 * x, 1.14 * y, text, ha="left" if x >= 0 else "right",
                va="center", fontsize=20, color="#3D4248", fontproperties=font)
    industry_en = {'\u94a2\u94c1': "Steel", '\u5efa\u6750': "Building materials", '\u6709\u8272': "Non-ferrous metals",
                   '\u5316\u5de5': "Chemicals", '\u77f3\u5316': "Petrochemicals", '\u7535\u529b': "Electricity",
                   '\u7164\u70ad': "Coal"}.get(industry, industry)
    ax.set_title(f"{industry_en} | {len(graph)} topics | {graph.number_of_edges()} links",
                 fontsize=16, pad=18, color="#30343A", fontproperties=font)
    ax.set_xlim(-1.50, 1.50)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / f"{industry}_\u4e00\u7ea7\u4e3b\u9898\u7f51\u7edc\u56fe"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(base.with_suffix("." + ext), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ===== 3. Load patent-topic mapping =====

if not MAPPING_FILE.is_file():
    raise FileNotFoundError(
        f"Mapping file not found: {MAPPING_FILE}"
    )

mapping_raw = pd.read_excel(
    MAPPING_FILE,
    sheet_name='\u7f51\u7edc\u6784\u5efa_\u4e00\u7ea7\u4e3b\u9898\u5206\u884c',
    dtype=str,
)

required = {
    '\u7533\u8bf7\u53f7',
    '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
    '\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0',
    '\u5339\u914d\u7edf\u4e00\u884c\u4e1a',
}

missing = required - set(
    mapping_raw.columns
)

if missing:
    raise ValueError(
        f"Missing mapping table fields: {sorted(missing)}"
    )

mapping_raw['\u7533\u8bf7\u53f7'] = (
    mapping_raw['\u7533\u8bf7\u53f7']
    .map(normalize_patent)
)

mapping_raw['\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0'] = (
    mapping_raw['\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0']
    .map(normalize_name)
)

mapping_raw['\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7'] = (
    mapping_raw['\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7']
    .map(parse_parent)
)

mapping_raw['_\u884c\u4e1a\u5217\u8868'] = (
    mapping_raw['\u5339\u914d\u7edf\u4e00\u884c\u4e1a']
    .map(split_industries)
)

mapping = mapping_raw.explode(
    '_\u884c\u4e1a\u5217\u8868',
    ignore_index=True,
)

mapping = mapping.rename(
    columns={'_\u884c\u4e1a\u5217\u8868': '\u884c\u4e1a'}
)

mapping = mapping.dropna(
    subset=[
        '\u884c\u4e1a',
        '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
    ]
)

mapping = mapping.loc[
    mapping['\u7533\u8bf7\u53f7'].ne("")
    & mapping['\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0'].ne("")
    ].copy()

mapping['\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7'] = (
    mapping['\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7']
    .astype(int)
)

# Count each patent-industry-secondary-primary topic combination once.
mapping = mapping.drop_duplicates(
    subset=[
        '\u884c\u4e1a',
        '\u7533\u8bf7\u53f7',
        '\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0',
        '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
    ]
)

# Count patents linking each secondary topic to each primary topic.
affiliation = (
    mapping.groupby(
        [
            '\u884c\u4e1a',
            '\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0',
            '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
        ],
        as_index=False,
    )['\u7533\u8bf7\u53f7']
    .nunique()
    .rename(
        columns={
            '\u7533\u8bf7\u53f7':
                '\u5f52\u5c5e\u4e13\u5229\u6570'
        }
    )
)

# A secondary topic may belong to multiple primary topics;
# Normalize affiliation weights so they sum to one.
affiliation['\u5f52\u5c5e\u6743\u91cd'] = (
        affiliation['\u5f52\u5c5e\u4e13\u5229\u6570']
        / affiliation.groupby(
    [
        '\u884c\u4e1a',
        '\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0',
    ]
)['\u5f52\u5c5e\u4e13\u5229\u6570']
        .transform("sum")
)

affiliation.to_csv(
    OUTPUT_DIR
    / '\u4e8c\u7ea7\u4e3b\u9898\u5230\u4e00\u7ea7\u4e3b\u9898_\u5206\u6570\u5f52\u5c5e\u8868.csv',
    index=False,
    encoding="utf-8-sig",
)

# ===== 4. Construct primary topic networks by industry =====

summary_rows = []
all_nodes = []
all_edges = []

for industry in INDUSTRIES:

    node_file = (
            NETWORK_DIR
            / f"{industry}_\u8282\u70b9\u4e0eLouvain\u793e\u533a.csv"
    )

    edge_file = (
            NETWORK_DIR
            / f"{industry}_\u4e3b\u9898\u8fde\u63a5\u8fb9.csv"
    )

    if not node_file.is_file():
        print(
            f"Skipping {industry}\uff1a"
            f"Cannot find {node_file.name}"
        )
        continue

    if not edge_file.is_file():
        print(
            f"Skipping {industry}\uff1a"
            f"Cannot find {edge_file.name}"
        )
        continue

    secondary_nodes = pd.read_csv(
        node_file,
        encoding="utf-8-sig",
        dtype={
            '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7': "Int64",
            '\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0': "string",
        },
    )

    secondary_edges = pd.read_csv(
        edge_file,
        encoding="utf-8-sig",
    )

    needed_nodes = {
        '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7',
        '\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0',
        'Louvain\u793e\u533a\u7f16\u53f7',
    }

    needed_edges = {
        '\u6e90\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7',
        '\u76ee\u6807\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7',
        'IPC\u5206\u5e03\u4f59\u5f26\u76f8\u4f3c\u5ea6',
    }

    if not needed_nodes.issubset(
            secondary_nodes.columns
    ):
        raise ValueError(
            f"{node_file.name} missing fields: "
            f"{sorted(needed_nodes - set(secondary_nodes.columns))}"
        )

    if not needed_edges.issubset(
            secondary_edges.columns
    ):
        raise ValueError(
            f"{edge_file.name} missing fields: "
            f"{sorted(needed_edges - set(secondary_edges.columns))}"
        )

    secondary_nodes[
        '\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0'
    ] = secondary_nodes[
        '\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0'
    ].map(normalize_name)

    secondary_nodes = (
        secondary_nodes.dropna(
            subset=[
                '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7',
                'Louvain\u793e\u533a\u7f16\u53f7',
            ]
        )
        .drop_duplicates(
            '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7'
        )
        .copy()
    )

    industry_mapping = affiliation.loc[
        affiliation['\u884c\u4e1a'].eq(
            industry
        )
    ]

    # Map each secondary topic node to one or more primary topics by name.
    node_affiliation = (
        secondary_nodes[
            [
                '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7',
                '\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0',
                'Louvain\u793e\u533a\u7f16\u53f7',
            ]
        ]
        .merge(
            industry_mapping[
                [
                    '\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0',
                    '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
                    '\u5f52\u5c5e\u4e13\u5229\u6570',
                    '\u5f52\u5c5e\u6743\u91cd',
                ]
            ],
            on='\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0',
            how="left",
            validate="one_to_many",
        )
    )

    unmatched = (
        node_affiliation.loc[
            node_affiliation[
                '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7'
            ].isna(),
            [
                '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7',
                '\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0',
            ],
        ]
        .drop_duplicates()
    )

    unmatched.to_csv(
        OUTPUT_DIR
        / f"{industry}_\u65e0\u6cd5\u6620\u5c04\u4e00\u7ea7\u4e3b\u9898\u7684\u4e8c\u7ea7\u4e3b\u9898.csv",
        index=False,
        encoding="utf-8-sig",
    )

    node_affiliation = (
        node_affiliation.dropna(
            subset=['\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7']
        )
        .copy()
    )

    if node_affiliation.empty:
        print(
            f"Skipping {industry}\uff1a"
            'No mappable secondary topics'
        )
        continue

    node_affiliation[
        '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7'
    ] = node_affiliation[
        '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7'
    ].astype(int)

    node_affiliation.to_csv(
        OUTPUT_DIR
        / f"{industry}_\u8282\u70b9\u5206\u6570\u5f52\u5c5e.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 4.1 Primary topic nodes and Louvain community composition
    # --------------------------------------------------------

    parent_rows = []

    for parent_id, group in (
            node_affiliation.groupby(
                '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7'
            )
    ):
        community_weights = (
            group.groupby(
                'Louvain\u793e\u533a\u7f16\u53f7'
            )['\u5f52\u5c5e\u6743\u91cd']
            .sum()
            .sort_values(
                ascending=False
            )
        )

        parent_rows.append({
            '\u884c\u4e1a': industry,
            '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7': parent_id,
            '\u5305\u542b\u4e8c\u7ea7\u4e3b\u9898\u6570': (
                group[
                    '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7'
                ].nunique()
            ),
            '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7': '\uff1b'.join(
                map(
                    str,
                    sorted(
                        group[
                            '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7'
                        ].astype(int)
                        .unique()
                    ),
                )
            ),
            '\u6d89\u53caLouvain\u793e\u533a\u7f16\u53f7': (
                '\uff1b'.join(
                    map(
                        str,
                        sorted(
                            group[
                                'Louvain\u793e\u533a\u7f16\u53f7'
                            ].astype(int)
                            .unique()
                        ),
                    )
                )
            ),
            '\u4e3b\u8981Louvain\u793e\u533a\u7f16\u53f7': (
                int(
                    community_weights
                    .index[0]
                )
            ),
            '\u4e8c\u7ea7\u4e3b\u9898\u5f52\u5c5e\u6743\u91cd\u5408\u8ba1': (
                group[
                    '\u5f52\u5c5e\u6743\u91cd'
                ].sum()
            ),
        })

    parent_nodes = pd.DataFrame(
        parent_rows
    )

    # --------------------------------------------------------
    # 4.2 Project secondary topic edges onto primary topics
    # --------------------------------------------------------

    secondary_edges[
        'IPC\u5206\u5e03\u4f59\u5f26\u76f8\u4f3c\u5ea6'
    ] = pd.to_numeric(
        secondary_edges[
            'IPC\u5206\u5e03\u4f59\u5f26\u76f8\u4f3c\u5ea6'
        ],
        errors="coerce",
    )

    secondary_edges = (
        secondary_edges.dropna(
            subset=[
                '\u6e90\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7',
                '\u76ee\u6807\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7',
                'IPC\u5206\u5e03\u4f59\u5f26\u76f8\u4f3c\u5ea6',
            ]
        )
        .copy()
    )

    source_map = (
        node_affiliation[
            [
                '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7',
                '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
                '\u5f52\u5c5e\u6743\u91cd',
            ]
        ]
        .rename(
            columns={
                '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7':
                    '\u6e90\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7',
                '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7':
                    '\u6e90\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
                '\u5f52\u5c5e\u6743\u91cd':
                    '\u6e90\u5f52\u5c5e\u6743\u91cd',
            }
        )
    )

    target_map = (
        node_affiliation[
            [
                '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7',
                '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
                '\u5f52\u5c5e\u6743\u91cd',
            ]
        ]
        .rename(
            columns={
                '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7':
                    '\u76ee\u6807\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7',
                '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7':
                    '\u76ee\u6807\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
                '\u5f52\u5c5e\u6743\u91cd':
                    '\u76ee\u6807\u5f52\u5c5e\u6743\u91cd',
            }
        )
    )

    projected = (
        secondary_edges.merge(
            source_map,
            on='\u6e90\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7',
            how="inner",
        )
        .merge(
            target_map,
            on='\u76ee\u6807\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7',
            how="inner",
        )
    )

    projected[
        '\u5206\u914d\u540e\u8fb9\u6743'
    ] = (
            projected[
                'IPC\u5206\u5e03\u4f59\u5f26\u76f8\u4f3c\u5ea6'
            ]
            * projected[
                '\u6e90\u5f52\u5c5e\u6743\u91cd'
            ]
            * projected[
                '\u76ee\u6807\u5f52\u5c5e\u6743\u91cd'
            ]
    )

    # Undirected network: standardize primary topic pair ordering.
    projected[
        '\u4e00\u7ea7\u4e3b\u9898\u8282\u70b91'
    ] = projected[
        [
            '\u6e90\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
            '\u76ee\u6807\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
        ]
    ].min(axis=1)

    projected[
        '\u4e00\u7ea7\u4e3b\u9898\u8282\u70b92'
    ] = projected[
        [
            '\u6e90\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
            '\u76ee\u6807\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
        ]
    ].max(axis=1)

    # Do not treat connections within a primary topic as self-loops.
    internal = projected.loc[
        projected[
            '\u4e00\u7ea7\u4e3b\u9898\u8282\u70b91'
        ].eq(
            projected[
                '\u4e00\u7ea7\u4e3b\u9898\u8282\u70b92'
            ]
        )
    ]

    internal_weight = (
        internal.groupby(
            '\u4e00\u7ea7\u4e3b\u9898\u8282\u70b91'
        )['\u5206\u914d\u540e\u8fb9\u6743']
        .sum()
        .to_dict()
    )

    parent_nodes[
        '\u4e00\u7ea7\u4e3b\u9898\u5185\u90e8\u8fde\u63a5\u6743\u91cd'
    ] = (
        parent_nodes[
            '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7'
        ]
        .map(internal_weight)
        .fillna(0.0)
    )

    cross = projected.loc[
        projected[
            '\u4e00\u7ea7\u4e3b\u9898\u8282\u70b91'
        ].ne(
            projected[
                '\u4e00\u7ea7\u4e3b\u9898\u8282\u70b92'
            ]
        )
    ]

    if cross.empty:
        parent_edges = pd.DataFrame(
            columns=[
                '\u884c\u4e1a',
                '\u6e90\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
                '\u76ee\u6807\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
                '\u4e00\u7ea7\u4e3b\u9898\u8fb9\u6743',
                '\u4e8c\u7ea7\u4e3b\u9898\u8fde\u63a5\u5206\u914d\u9879\u6570',
            ]
        )
    else:
        parent_edges = (
            cross.groupby(
                [
                    '\u4e00\u7ea7\u4e3b\u9898\u8282\u70b91',
                    '\u4e00\u7ea7\u4e3b\u9898\u8282\u70b92',
                ],
                as_index=False,
            )
            .agg(
                **{'\u4e00\u7ea7\u4e3b\u9898\u8fb9\u6743': (
                    '\u5206\u914d\u540e\u8fb9\u6743',
                    "sum",
                )},
                **{'\u4e8c\u7ea7\u4e3b\u9898\u8fde\u63a5\u5206\u914d\u9879\u6570': (
                    '\u5206\u914d\u540e\u8fb9\u6743',
                    "size",
                )},
            )
            .rename(columns={
                '\u4e00\u7ea7\u4e3b\u9898\u8282\u70b91':
                    '\u6e90\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
                '\u4e00\u7ea7\u4e3b\u9898\u8282\u70b92':
                    '\u76ee\u6807\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7',
            })
        )

        parent_edges.insert(
            0,
            '\u884c\u4e1a',
            industry,
        )

    # --------------------------------------------------------
    # 4.3 Network metrics and adjacency matrices
    # --------------------------------------------------------

    graph = nx.Graph()

    graph.add_nodes_from(
        parent_nodes[
            '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7'
        ].astype(int)
    )

    for row in parent_edges.itertuples(
            index=False
    ):
        graph.add_edge(
            int(
                getattr(row, '\u6e90\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7')
            ),
            int(
                getattr(row, '\u76ee\u6807\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7')
            ),
            weight=float(
                getattr(row, '\u4e00\u7ea7\u4e3b\u9898\u8fb9\u6743')
            ),
        )

    parent_nodes['\u5ea6'] = (
        parent_nodes[
            '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7'
        ]
        .map(
            dict(
                graph.degree()
            )
        )
    )

    parent_nodes['\u52a0\u6743\u5ea6'] = (
        parent_nodes[
            '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7'
        ]
        .map(
            dict(
                graph.degree(
                    weight="weight"
                )
            )
        )
    )

    n = graph.number_of_nodes()

    summary_rows.append({
        '\u884c\u4e1a': industry,
        '\u4e00\u7ea7\u4e3b\u9898\u6570': n,
        '\u4e00\u7ea7\u4e3b\u9898\u8fde\u63a5\u6570': (
            graph.number_of_edges()
        ),
        '\u7f51\u7edc\u5bc6\u5ea6': (
            nx.density(graph)
            if n > 1
            else np.nan
        ),
        '\u5e73\u5747\u5ea6': (
            sum(
                dict(
                    graph.degree()
                ).values()
            ) / n
            if n
            else np.nan
        ),
        '\u8fde\u901a\u5206\u91cf\u6570': (
            nx.number_connected_components(
                graph
            )
            if n
            else 0
        ),
        '\u672a\u6620\u5c04\u4e8c\u7ea7\u4e3b\u9898\u6570': (
            len(unmatched)
        ),
    })

    adjacency = (
        nx.to_pandas_adjacency(
            graph,
            nodelist=sorted(
                graph.nodes
            ),
            weight="weight",
        )
    )

    adjacency.index.name = (
        '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7'
    )

    parent_nodes.to_csv(
        OUTPUT_DIR
        / f"{industry}_\u4e00\u7ea7\u4e3b\u9898\u8282\u70b9.csv",
        index=False,
        encoding="utf-8-sig",
    )

    parent_edges.to_csv(
        OUTPUT_DIR
        / f"{industry}_\u4e00\u7ea7\u4e3b\u9898\u8fde\u63a5\u8fb9.csv",
        index=False,
        encoding="utf-8-sig",
    )

    adjacency.to_csv(
        OUTPUT_DIR
        / f"{industry}_\u4e00\u7ea7\u4e3b\u9898\u90bb\u63a5\u77e9\u9635.csv",
        encoding="utf-8-sig",
    )

    draw_industry_network(
        industry, graph, parent_nodes, OUTPUT_DIR / '\u884c\u4e1a\u7f51\u7edc\u56fe'
    )

    all_nodes.append(parent_nodes)
    all_edges.append(parent_edges)

    print(
        f"{industry}\uff1a"
        f"{n} primary topics, "
        f"{graph.number_of_edges()} edges; "
        f"{len(unmatched)} unmapped secondary topics"
    )

# ===== 5. Summary =====

if all_nodes:
    pd.concat(
        all_nodes,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR
        / '\u4e03\u884c\u4e1a_\u4e00\u7ea7\u4e3b\u9898\u8282\u70b9\u6c47\u603b.csv',
        index=False,
        encoding="utf-8-sig",
    )

if all_edges:
    pd.concat(
        all_edges,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR
        / '\u4e03\u884c\u4e1a_\u4e00\u7ea7\u4e3b\u9898\u8fde\u63a5\u8fb9\u6c47\u603b.csv',
        index=False,
        encoding="utf-8-sig",
    )

summary = pd.DataFrame(
    summary_rows
)

summary.to_csv(
    OUTPUT_DIR
    / '\u4e03\u884c\u4e1a_\u4e00\u7ea7\u4e3b\u9898\u7f51\u7edc\u7279\u5f81.csv',
    index=False,
    encoding="utf-8-sig",
)

print(f"\nOutput directory: {OUTPUT_DIR}")
print(summary.to_string(index=False))
