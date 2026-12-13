
# Original input schema keys (Unicode escapes preserve compatibility).
_SOURCE_KEY_1 = '\u884c\u4e1a'

from pathlib import Path
import re

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from matplotlib import pyplot as plt
from matplotlib import patheffects
from matplotlib.font_manager import FontProperties
import matplotlib
matplotlib.use("Agg")
import math
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, to_hex
from matplotlib.patches import Rectangle
from matplotlib.patches import Circle
# ===== 1. Parameters =====

DATA_DIR = Path('F:\\\u8bba\u6587\\20261012\\\u4f4e\u78b3\u6280\u672f\\Patent\\\u6570\u636e')
INPUT_FILE = DATA_DIR / '\u4e3b\u9898.xlsx'
OUTPUT_DIR = DATA_DIR / "Output" / '\u7f51\u7edc'

TOP_K = 5
RANDOM_STATE = 42
LOUVAIN_RESOLUTION = 1.0

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ===== 2. Helper functions =====

def split_topics(value):
    """Split multiple secondary topics in a cell."""
    if pd.isna(value):
        return []

    return list(dict.fromkeys(
        item.strip()
        for item in re.split('[;\uff1b|\\n]+', str(value))
        if item.strip()
        and item.strip().lower() not in {"none", "nan", "null"}
    ))


def extract_ipc_subclasses(value):
    """Extract IPC subclasses from the IPC column, e.g. H01F1/057 -> H01F and C22C19/05 -> C22C."""
    if pd.isna(value):
        return []

    text = str(value).upper()

    return sorted(set(
        re.findall(r"[A-HY]\d{2}[A-Z]", text)
    ))


def clean_parent(value):
    """Retain non-noise primary topic IDs."""
    if pd.isna(value):
        return []

    parents = []

    for item in re.split('[;\uff1b,\\s]+', str(value).strip()):
        if not item:
            continue

        try:
            number = int(float(item))
        except ValueError:
            continue

        if number >= 0:
            parents.append(number)

    return sorted(set(parents))


def make_topk_edges(similarity, topic_ids, k):
    """Select the k most similar other topics for each topic. Retain an undirected edge if either endpoint selects the other."""
    edges = {}

    n_topics = len(topic_ids)

    for i in range(n_topics):
        candidates = [
            j
            for j in range(n_topics)
            if j != i and similarity[i, j] > 0
        ]

        candidates.sort(
            key=lambda j: (
                -similarity[i, j],
                topic_ids[j],
            )
        )

        for j in candidates[:k]:
            u, v = sorted(
                (topic_ids[i], topic_ids[j])
            )

            edges[(u, v)] = float(
                similarity[i, j]
            )

    return edges


# ===== 3. Load, expand industries, and deduplicate =====

if not INPUT_FILE.is_file():
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

df = pd.read_excel(
    INPUT_FILE,
    sheet_name=0,
    dtype=str,
    keep_default_na=False,
)

required = {
    '\u7533\u8bf7\u53f7',
    '\u5339\u914d\u7edf\u4e00\u884c\u4e1a',
    '\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0',
    "IPC",
}
missing = required - set(df.columns)

if missing:
    raise ValueError(
        f"Missing input fields: {sorted(missing)}\uff1b"
        f"Available fields: {df.columns.tolist()}"
    )

if '\u4e00\u7ea7\u4e3b\u9898' not in df.columns:
    df['\u4e00\u7ea7\u4e3b\u9898'] = ""


def split_industries(value):
    """Split repeated or multiple industry labels into an industry list."""
    return [
        item.strip()
        for item in re.split('[;\uff1b,\uff0c\u3001|\\n]+', str(value))
        if item.strip()
        and item.strip().lower() not in {"none", "nan", "null"}
    ]


records = []

for patent, industry_cell, parent_cell, topic_cell, ipc_cell in df[
    [
        '\u7533\u8bf7\u53f7',
        '\u5339\u914d\u7edf\u4e00\u884c\u4e1a',
        '\u4e00\u7ea7\u4e3b\u9898',
        '\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0',
        "IPC",
    ]
].itertuples(index=False, name=None):

    patent = str(patent).strip()
    industries = split_industries(industry_cell)
    topics = split_topics(topic_cell)
    ipcs = extract_ipc_subclasses(ipc_cell)
    parents = clean_parent(parent_cell)

    if not patent or not industries or not topics or not ipcs:
        continue

    # Primary topics may be missing without affecting IPC network construction.
    parent_value = parents[0] if parents else pd.NA

    # Expand rows first; duplicate industries are removed below.
    for industry in industries:
        for topic in topics:
            for ipc in ipcs:
                records.append({
                    '\u7533\u8bf7\u53f7': patent,
                    '\u884c\u4e1a': industry,
                    '\u4e8c\u7ea7\u4e3b\u9898': topic,
                    'IPC\u5c0f\u7c7b': ipc,
                    '\u4e00\u7ea7\u4e3b\u9898': parent_value,
                })

cleaned = pd.DataFrame(records)

if cleaned.empty:
    raise ValueError(
        'No valid records extracted; check application number, industry, '
        'secondary topic name, and IPC columns.'
    )

before_dedup = len(cleaned)

# Count each patent once per industry, secondary topic, and IPC subclass.
# This removes duplicate rows created by repeated industry labels.
cleaned = (
    cleaned
    .drop_duplicates(
        subset=[
            '\u884c\u4e1a',
            '\u7533\u8bf7\u53f7',
            '\u4e8c\u7ea7\u4e3b\u9898',
            'IPC\u5c0f\u7c7b',
        ]
    )
    .reset_index(drop=True)
)

all_topics = sorted(
    cleaned['\u4e8c\u7ea7\u4e3b\u9898'].unique()
)

topic_to_id = {
    topic: number
    for number, topic in enumerate(
        all_topics,
        start=1,
    )
}

cleaned['\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7'] = (
    cleaned['\u4e8c\u7ea7\u4e3b\u9898'].map(topic_to_id)
)

pd.DataFrame({
    '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7': list(topic_to_id.values()),
    '\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0': list(topic_to_id.keys()),
}).to_csv(
    OUTPUT_DIR / '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7\u5bf9\u7167\u8868.csv',
    index=False,
    encoding="utf-8-sig",
)

print(f"Original input rows: {len(df):,}")
print(f"Records after industry and topic expansion: {before_dedup:,}")
print(f"Valid records after deduplication: {len(cleaned):,}")
print(f"Removed duplicate records: {before_dedup - len(cleaned):,}")
print(
    'Industries included in calculations: '
    f"{sorted(cleaned[_SOURCE_KEY_1].unique())}"
)












FONT_FILE = Path(
    r"D:\PycharmProjects\PythonProject\Times New Roman.ttf"
)

# Use the first two palettes; generate additional shades for more communities.
BASE_COLORS = [
    "#CB6375", "#EB99A7", "#F5B5B8", "#F4D6D3",
    "#B9DBAB", "#E3ECB2", "#F9DCA7", "#FDF5DE",
]


def community_palette(community_ids):
    """Assign a different color to each community. Generate shades of the base colors when additional colors are needed."""
    ids = sorted(community_ids)
    result = {}

    for index, community in enumerate(ids):
        base = np.array(
            to_rgb(BASE_COLORS[index % len(BASE_COLORS)])
        )

        cycle = index // len(BASE_COLORS)

        if cycle == 0:
            color = base
        elif cycle % 2:
            # Darken for visibility against a white background.
            color = base * max(
                0.58,
                0.82 - 0.08 * (cycle - 1),
            )
        else:
            # Lighten slightly.
            factor = min(
                0.24,
                0.10 + 0.04 * cycle,
            )
            color = base + (1 - base) * factor

        result[community] = to_hex(
            np.clip(color, 0, 1)
        )

    return result


def radial_layout(
    graph,
    community_of,
    node_sizes,
    core_fraction=0.22,
):
    """Circular core with outer concentric rings. Returns positions, core_diameter, core_diameter, max_radius."""
    nodes = list(graph.nodes)
    degree = dict(graph.degree(weight="weight"))

    ordered = sorted(
        nodes,
        key=lambda node: (
            -degree[node],
            node,
        ),
    )

    core_count = max(
        1,
        math.ceil(len(nodes) * core_fraction),
    )

    core_nodes = ordered[:core_count]
    outer_nodes = ordered[core_count:]

    outer_nodes.sort(
        key=lambda node: (
            community_of[node],
            -degree[node],
            node,
        )
    )

    max_diameter = math.sqrt(
        max(node_sizes.values())
    )

    # Minimum target spacing between node centers.
    spacing = max(
        max_diameter + 16,
        36,
    )

    positions = {}

    # ========================================================
    # Generate hexagonal grid points inside the circular core
    # ========================================================

    vertical_step = (
        spacing * math.sqrt(3) / 2
    )

    grid_range = max(
        3,
        math.ceil(math.sqrt(core_count)) + 2,
    )

    candidate_points = []

    for row in range(
        -grid_range,
        grid_range + 1,
    ):
        horizontal_shift = (
            spacing / 2
            if row % 2
            else 0
        )

        for col in range(
            -grid_range,
            grid_range + 1,
        ):
            x = (
                col * spacing
                + horizontal_shift
            )
            y = row * vertical_step

            radius = math.hypot(x, y)

            candidate_points.append(
                (radius, math.atan2(y, x), x, y)
            )

    # Select points outward from the center to form an approximately circular core.
    candidate_points.sort(
        key=lambda item: (
            item[0],
            item[1],
        )
    )

    selected_points = (
        candidate_points[:core_count]
    )

    for node, (_, _, x, y) in zip(
        core_nodes,
        selected_points,
    ):
        positions[node] = (x, y)

    occupied_radius = max(
        (
            math.hypot(x, y)
            for x, y in positions.values()
        ),
        default=0,
    )

    # Leave space between the circular boundary and outermost core nodes.
    core_radius = (
        occupied_radius
        + max_diameter / 2
        + spacing * 0.45
    )

    # ========================================================
    # Outer concentric rings
    # ========================================================

    first_radius = (
        core_radius
        + spacing * 1.4
    )

    ring_gap = spacing * 1.25

    cursor = 0
    ring_number = 0

    while cursor < len(outer_nodes):
        radius = (
            first_radius
            + ring_number * ring_gap
        )

        capacity = max(
            6,
            int(
                2 * math.pi * radius
                / (spacing * 1.2)
            ),
        )

        ring_nodes = outer_nodes[
            cursor:cursor + capacity
        ]

        count = len(ring_nodes)

        phase = (
            math.pi / 2
            + (
                math.pi / count
                if ring_number % 2
                else 0
            )
        )

        for index, node in enumerate(
            ring_nodes
        ):
            angle = (
                phase
                + 2 * math.pi
                * index / count
            )

            positions[node] = (
                radius * math.cos(angle),
                radius * math.sin(angle),
            )

        cursor += count
        ring_number += 1

    max_radius = (
        first_radius
        + (ring_number - 1) * ring_gap
        if ring_number > 0
        else core_radius
    )

    core_diameter = 2 * core_radius

    return (
        positions,
        core_diameter,
        core_diameter,
        max_radius,
    )

def draw_topic_network(
    graph,
    community_of,
    industry,
    output_dir,
    seed=2026,
):
    """Draw a white-background topic network with a central core and outer radial rings."""

    if graph.number_of_nodes() == 0:
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    nodes = list(graph.nodes)
    communities = sorted({
        community_of[node] for node in nodes
    })

    colors = community_palette(communities)

    weighted_degree = dict(
        graph.degree(weight="weight")
    )

    values = np.log1p(
        np.array(
            [weighted_degree[node] for node in nodes],
            dtype=float,
        )
    )

    # Node sizes vary continuously without a top-15% threshold.
    if np.ptp(values) > 0:
        sizes = (
            165
            + 230
            * (values - values.min())
            / np.ptp(values)
        )
    else:
        sizes = np.full(len(nodes), 260.0)

    node_sizes = {
        node: float(size)
        for node, size in zip(nodes, sizes)
    }

    positions, box_width, box_height, max_radius = (
        radial_layout(
            graph,
            community_of,
            node_sizes,
            core_fraction=0.22,
        )
    )

    # Set coordinates and canvas in points to avoid layout compression on export.
    limit = max_radius + 90
    canvas_points = 2 * limit

    fig_size = max(
        13,
        canvas_points / 72,
    )

    fig, ax = plt.subplots(
        figsize=(fig_size, fig_size),
        facecolor="white",
    )

    ax.set_facecolor("white")
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.set_position([0.04, 0.04, 0.92, 0.90])



    core_radius = box_width / 2

    frame = Circle(
        (0, 0),
        radius=core_radius,
        fill=False,
        edgecolor="#76818C",
        linewidth=1.0,
        alpha=0.75,
        zorder=1,
    )

    ax.add_patch(frame)

    # -------- Edges: same color within communities, light gray across communities --------

    internal_edges = {
        community: []
        for community in communities
    }
    cross_edges = []

    for u, v in graph.edges:
        if community_of[u] == community_of[v]:
            internal_edges[
                community_of[u]
            ].append((u, v))
        else:
            cross_edges.append((u, v))

    if cross_edges:
        nx.draw_networkx_edges(
            graph,
            positions,
            edgelist=cross_edges,
            edge_color="#A7B2BB",
            width=0.65,
            alpha=0.18,
            ax=ax,
        )

    for community in communities:
        edges = internal_edges[community]

        if edges:
            nx.draw_networkx_edges(
                graph,
                positions,
                edgelist=edges,
                edge_color=colors[community],
                width=0.9,
                alpha=0.42,
                ax=ax,
            )

    # -------- Nodes: one color per community --------

    for community in communities:
        members = [
            node for node in nodes
            if community_of[node] == community
        ]

        nx.draw_networkx_nodes(
            graph,
            positions,
            nodelist=members,
            node_size=[
                node_sizes[node]
                for node in members
            ],
            node_color=colors[community],
            edgecolors="#4A5560",
            linewidths=0.5,
            alpha=0.97,
            ax=ax,
        )

    font = (
        FontProperties(fname=str(FONT_FILE))
        if FONT_FILE.is_file()
        else FontProperties(family="DejaVu Sans")
    )

    # Display secondary topic IDs only.
    for node in nodes:
        x, y = positions[node]

        ax.text(
            x,
            y,
            str(node),
            ha="center",
            va="center",
            color="#253039",
            fontsize=18,
            fontweight="bold",
            fontproperties=font,
            zorder=10,
        )

    title = (
        f"{len(nodes)} topics | "
        f"{graph.number_of_edges()} links | "
        f"{len(communities)} communities"
    )

    ax.set_title(
        title,
        color="#27333C",
        fontsize=17,
        fontproperties=font,
        pad=15,
    )

    ax.axis("off")

    base = output_dir / (
        f"{industry}_IPC\u4e3b\u9898\u793e\u533a\u7f51\u7edc_\u653e\u5c04\u5e03\u5c40"
    )

    for suffix in [".png", ".pdf", ".svg"]:
        save_args = {
            "facecolor": "white",
        }

        if suffix in {".png", ".pdf"}:
            save_args["dpi"] = 600

        fig.savefig(
            base.with_suffix(suffix),
            **save_args,
        )

    plt.close(fig)



# ===== 4. Construct topic-IPC networks, run Louvain analysis, and plot by industry =====

summary_rows = []

for industry, part in cleaned.groupby('\u884c\u4e1a', sort=True):

    print(f"\nProcessing industry: {industry}")

    # --------------------------------------------------------
    # 4.1 Topic-IPC distribution matrix
    # Rows are secondary topics; columns are IPC subclasses;
    # Cells contain the corresponding unique patent counts.
    # --------------------------------------------------------

    distribution = (
        part.groupby(
            ['\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7', 'IPC\u5c0f\u7c7b']
        )['\u7533\u8bf7\u53f7']
        .nunique()
        .unstack(fill_value=0)
        .sort_index()
    )

    topic_ids = distribution.index.astype(int).tolist()

    if not topic_ids:
        print(f"{industry}: no valid topics; skipping.")
        continue

    # --------------------------------------------------------
    # 4.2 Calculate cosine similarity between topic IPC distributions
    # --------------------------------------------------------

    similarity = cosine_similarity(
        distribution.to_numpy(dtype=float)
    )

    np.fill_diagonal(similarity, 0.0)

    similarity_table = pd.DataFrame(
        similarity,
        index=topic_ids,
        columns=topic_ids,
    )

    similarity_table.index.name = '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7'

    # Select the TOP_K most similar topics for each topic.
    # Retain an undirected edge if either endpoint selects the other.
    edge_weights = make_topk_edges(
        similarity=similarity,
        topic_ids=topic_ids,
        k=TOP_K,
    )

    # --------------------------------------------------------
    # 4.3 Construct an undirected weighted NetworkX graph
    # --------------------------------------------------------

    graph = nx.Graph()

    for topic_id in topic_ids:

        rows = part.loc[
            part['\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7'].eq(topic_id)
        ]

        # Primary topics may be empty; they are explanatory node attributes only.
        parent_counts = (
            rows['\u4e00\u7ea7\u4e3b\u9898']
            .dropna()
            .value_counts()
        )

        parent = (
            int(parent_counts.index[0])
            if not parent_counts.empty
            else None
        )

        graph.add_node(
            topic_id,
            name=rows['\u4e8c\u7ea7\u4e3b\u9898'].iloc[0],
            parent=parent,
            patent_count=rows['\u7533\u8bf7\u53f7'].nunique(),
        )

    for (u, v), weight in edge_weights.items():
        graph.add_edge(
            u,
            v,
            weight=float(weight),
        )

    # --------------------------------------------------------
    # 4.4 Louvain community detection
    # --------------------------------------------------------

    if graph.number_of_nodes() >= 2:
        communities = nx.community.louvain_communities(
            graph,
            weight="weight",
            resolution=LOUVAIN_RESOLUTION,
            seed=RANDOM_STATE,
        )
    else:
        communities = [set(graph.nodes())]

    # Sort by community size for reproducible IDs starting at 1.
    communities = sorted(
        communities,
        key=lambda group: (
            -len(group),
            min(group),
        ),
    )

    community_of = {}

    for community_number, members in enumerate(
        communities,
        start=1,
    ):
        for node in members:
            community_of[node] = community_number

    # --------------------------------------------------------
    # 4.5 Organize node results
    # --------------------------------------------------------

    node_rows = []

    for node, attrs in graph.nodes(data=True):

        node_rows.append({
            '\u884c\u4e1a': industry,
            '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7': node,
            '\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0': attrs["name"],
            '\u4e00\u7ea7\u4e3b\u9898\u7f16\u53f7': attrs["parent"],
            '\u4e3b\u9898\u53bb\u91cd\u4e13\u5229\u6570': attrs["patent_count"],
            'Louvain\u793e\u533a\u7f16\u53f7': community_of[node],
            '\u8282\u70b9\u5ea6': graph.degree(node),
            '\u52a0\u6743\u5ea6': graph.degree(
                node,
                weight="weight",
            ),
        })

    nodes = pd.DataFrame(node_rows)

    # --------------------------------------------------------
    # 4.6 Organize edge results
    # --------------------------------------------------------

    edge_rows = []

    for u, v, attrs in graph.edges(data=True):

        edge_rows.append({
            '\u884c\u4e1a': industry,
            '\u6e90\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7': u,
            '\u76ee\u6807\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7': v,
            '\u6e90\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0': graph.nodes[u]["name"],
            '\u76ee\u6807\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0': graph.nodes[v]["name"],
            'IPC\u5206\u5e03\u4f59\u5f26\u76f8\u4f3c\u5ea6': attrs["weight"],
            '\u6e90\u793e\u533a\u7f16\u53f7': community_of[u],
            '\u76ee\u6807\u793e\u533a\u7f16\u53f7': community_of[v],
            '\u662f\u5426\u8de8\u793e\u533a': (
                community_of[u] != community_of[v]
            ),
        })

    edges = pd.DataFrame(
        edge_rows,
        columns=[
            '\u884c\u4e1a',
            '\u6e90\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7',
            '\u76ee\u6807\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7',
            '\u6e90\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0',
            '\u76ee\u6807\u4e8c\u7ea7\u4e3b\u9898\u540d\u79f0',
            'IPC\u5206\u5e03\u4f59\u5f26\u76f8\u4f3c\u5ea6',
            '\u6e90\u793e\u533a\u7f16\u53f7',
            '\u76ee\u6807\u793e\u533a\u7f16\u53f7',
            '\u662f\u5426\u8de8\u793e\u533a',
        ],
    )

    # --------------------------------------------------------
    # 4.7 Export IPC distribution, similarity, and adjacency matrices
    # --------------------------------------------------------

    ipc_distribution = distribution.copy()
    ipc_distribution.index.name = '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7'

    adjacency = nx.to_pandas_adjacency(
        graph,
        nodelist=topic_ids,
        weight="weight",
    )

    adjacency.index.name = '\u4e8c\u7ea7\u4e3b\u9898\u7f16\u53f7'

    prefix = OUTPUT_DIR / industry

    nodes.to_csv(
        f"{prefix}_\u8282\u70b9\u4e0eLouvain\u793e\u533a.csv",
        index=False,
        encoding="utf-8-sig",
    )

    edges.to_csv(
        f"{prefix}_\u4e3b\u9898\u8fde\u63a5\u8fb9.csv",
        index=False,
        encoding="utf-8-sig",
    )

    ipc_distribution.to_csv(
        f"{prefix}_\u4e3b\u9898IPC\u4e13\u5229\u6570\u77e9\u9635.csv",
        encoding="utf-8-sig",
    )

    similarity_table.to_csv(
        f"{prefix}_\u5b8c\u6574IPC\u76f8\u4f3c\u5ea6\u77e9\u9635.csv",
        encoding="utf-8-sig",
    )

    adjacency.to_csv(
        f"{prefix}_TopK\u7f51\u7edc\u90bb\u63a5\u77e9\u9635.csv",
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 4.8 Plot the dark-themed community network
    # --------------------------------------------------------

    draw_topic_network(
        graph=graph,
        community_of=community_of,
        industry=industry,
        output_dir=OUTPUT_DIR,
        seed=RANDOM_STATE,
    )

    # --------------------------------------------------------
    # 4.9 Summarize metrics
    # --------------------------------------------------------

    if graph.number_of_edges() > 0:
        modularity = nx.community.modularity(
            graph,
            communities,
            weight="weight",
        )
    else:
        modularity = np.nan

    summary_rows.append({
        '\u884c\u4e1a': industry,
        '\u53bb\u91cd\u4e13\u5229\u6570': part['\u7533\u8bf7\u53f7'].nunique(),
        '\u4e8c\u7ea7\u4e3b\u9898\u6570': graph.number_of_nodes(),
        'IPC\u5c0f\u7c7b\u6570': distribution.shape[1],
        '\u7f51\u7edc\u8fb9\u6570': graph.number_of_edges(),
        'Louvain\u793e\u533a\u6570': len(communities),
        '\u6a21\u5757\u5ea6': modularity,
    })

    print(
        f"{industry}\uff1a"
        f"{graph.number_of_nodes()} secondary topics, "
        f"{graph.number_of_edges()} edges, "
        f"{len(communities)} Louvain communities"
    )


# ===== 4.10 Export summaries for seven industries =====

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    OUTPUT_DIR / '\u4e03\u884c\u4e1a_IPC\u4e3b\u9898\u7f51\u7edc\u6c47\u603b.csv',
    index=False,
    encoding="utf-8-sig",
)

print(f"\nResult output directory: {OUTPUT_DIR}")

if not summary.empty:
    print(summary.to_string(index=False))
else:
    print('No valid industry networks; check cleaned data.')

    plt.close(fig)
print(f"\nResults directory: {OUTPUT_DIR}")
print(summary.to_string(index=False))