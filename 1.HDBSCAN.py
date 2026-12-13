# -*- coding: utf-8 -*-
"""HDBSCAN clustering and visualization of TopicGPT topics.

Inputs: topic JSONL with the responses field; patent-topic CSV with application number,
application date, matched industry and topic name.
Outputs: clustering details, cluster summary, patent-topic cluster mapping,
and network/membership-strength figures in SVG and PNG."""

# Original input schema keys (Unicode escapes preserve compatibility).
_SOURCE_KEY_1 = '\u7533\u8bf7\u53f7'
_SOURCE_KEY_2 = '\u4e00\u7ea7\u4e3b\u9898'
_SOURCE_KEY_3 = '\u4e8c\u7ea7\u4e3b\u9898'


import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import matplotlib
from matplotlib import font_manager

FONT_FILE = r"D:\PycharmProjects\PythonProject\Times New Roman.ttf"

font_manager.fontManager.addfont(FONT_FILE)
font_name = font_manager.FontProperties(fname=FONT_FILE).get_name()

matplotlib.rcParams.update({
    "font.family": font_name,
    "axes.unicode_minus": False,
    "svg.fonttype": "none",  # Preserve editable text in SVG
})
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import hsv_to_rgb
from scipy.sparse import hstack
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_distances
import platform
import sys

import matplotlib
import numpy
import pandas
import scipy
import sklearn

print('Operating system: ', platform.platform())
print('Python: ', sys.version.split()[0])
print('CPU: ', platform.processor() or 'Check system information')
print('NumPy: ', numpy.__version__)
print('pandas: ', pandas.__version__)
print('SciPy: ', scipy.__version__)
print('scikit-learn: ', sklearn.__version__)
print('Matplotlib: ', matplotlib.__version__)

try:
    import torch

    print('PyTorch: ', torch.__version__)
    print('CUDA available: ', torch.cuda.is_available())

    if torch.cuda.is_available():
        print('GPU: ', torch.cuda.get_device_name(0))
        print('PyTorch CUDA version: ', torch.version.cuda)

except ImportError:
    print('PyTorch is not installed in the current environment')
# ============================================================
# 1. Parameters and paths
# ============================================================

DATA_DIR = Path('F:\\\u8bba\u6587\\20261012\\\u4f4e\u78b3\u6280\u672f\\Patent\\\u6570\u636e')

TOPIC_FILE = DATA_DIR / '\u4e3b\u9898.jsonl'
PATENT_FILE = DATA_DIR / 'patents_\u5339\u914d\u4e3b\u9898.csv'

OUTPUT_DIR = DATA_DIR / "Output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_CLUSTER_SIZE = 5
MIN_SAMPLES = 2
RANDOM_STATE = 42

csv.field_size_limit(100_000_000)

for file_path in (TOPIC_FILE, PATENT_FILE):
    if not file_path.is_file():
        raise FileNotFoundError(f"Input file not found: {file_path}")


# ============================================================
# 2. Helper functions
# ============================================================

def parse_responses(response):
    """Extract topic names and definitions from the following format:

    [1] Topic name: Definition
    [1] Another topic: Definition

    None, null and empty responses return an empty list."""
    if response is None:
        return []

    response = str(response).strip()

    if response.lower() in {"", "none", "null"}:
        return []

    items = re.split(r"\n\s*(?=\[\d+\])", response)
    results = []

    for item in items:
        match = re.match(
            '^\\s*\\[\\d+\\]\\s*(.+?)\\s*[:\uff1a]\\s*(.+?)\\s*$',
            item,
            flags=re.DOTALL,
        )

        if match:
            name = re.sub(r"\s+", " ", match.group(1)).strip()
            definition = re.sub(r"\s+", " ", match.group(2)).strip()

            if name and definition:
                results.append((name, definition))

    return results


def split_patent_topics(value):
    """Split multiple topics separated by ASCII semicolons in the patent table."""
    if value is None:
        return []

    value = str(value).strip()

    if value.lower() in {"", "none", "null"}:
        return []

    names = []

    for item in value.split(";"):
        name = re.sub(r"\s+", " ", item).strip()

        if name and name.lower() not in {"none", "null"}:
            if name not in names:
                names.append(name)

    return names


def safe_to_csv(frame, preferred_path):
    """If the target file is locked by Excel or another program, save a timestamped alternative."""
    try:
        frame.to_csv(
            preferred_path,
            index=False,
            encoding="utf-8-sig",
        )
        return preferred_path

    except PermissionError:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        alternative_path = preferred_path.with_name(
            f"{preferred_path.stem}_{timestamp}{preferred_path.suffix}"
        )

        frame.to_csv(
            alternative_path,
            index=False,
            encoding="utf-8-sig",
        )

        print(
            f"Original file may be locked; saved instead as: {alternative_path}"
        )
        return alternative_path


# ============================================================
# 3. Extract topics and definitions from TopicGPT results
# ============================================================

definitions = defaultdict(list)

jsonl_count = 0
none_response_count = 0
unparsed_response_count = 0

with TOPIC_FILE.open("r", encoding="utf-8-sig") as f:
    for line_number, line in enumerate(f, start=1):
        if not line.strip():
            continue

        jsonl_count += 1
        record = json.loads(line)

        response = record.get("responses")
        parsed = parse_responses(response)

        if not parsed:
            if response is None or str(response).strip().lower() in {
                "",
                "none",
                "null",
            }:
                none_response_count += 1
            else:
                unparsed_response_count += 1

            continue

        # Count each topic only once per record
        seen_in_record = set()

        for name, definition in parsed:
            if name not in seen_in_record:
                definitions[name].append(definition)
                seen_in_record.add(name)

if not definitions:
    raise ValueError(
        'No topics extracted from responses; check the JSONL format.'
    )

if unparsed_response_count:
    print(
        f"Warning: {unparsed_response_count} nonempty responses "
        'could not be parsed; check for alternative output formats.'
    )

topic_names = sorted(definitions)

# A topic may have slightly different definitions;
# Use the most frequent definition as the representative definition.
representative_definitions = {
    name: Counter(definitions[name]).most_common(1)[0][0]
    for name in topic_names
}

documents = [
    f"{name} {representative_definitions[name]}"
    for name in topic_names
]

print(f"JSONL records: {jsonl_count}")
print(f"Records with None or empty responses: {none_response_count}")
print(f"Original topics: {len(topic_names)}")


# ============================================================
# 4. Topic text vectors and cosine distances
# ============================================================

word_vectors = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words="english",
    sublinear_tf=True,
).fit_transform(documents)

char_vectors = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    min_df=2,
).fit_transform(documents)

vectors = hstack(
    [
        word_vectors,
        char_vectors * 0.5,
    ],
    format="csr",
)

distance_matrix = cosine_distances(vectors)

# Remove floating-point errors to ensure a symmetric nonnegative distance matrix
distance_matrix = (
    distance_matrix + distance_matrix.T
) / 2

distance_matrix[distance_matrix < 0] = 0
np.fill_diagonal(distance_matrix, 0)


# ============================================================
# 5. HDBSCAN clustering
# ============================================================

clusterer = HDBSCAN(
    min_cluster_size=MIN_CLUSTER_SIZE,
    min_samples=MIN_SAMPLES,
    metric="precomputed",
    copy=True,
)

clusterer.fit(distance_matrix)

cluster_labels = np.asarray(clusterer.labels_)
cluster_strength = np.asarray(
    clusterer.probabilities_,
    dtype=float,
)

topic_to_cluster = dict(
    zip(topic_names, cluster_labels)
)

cluster_ids = sorted(
    set(cluster_labels) - {-1}
)

noise_count = int(
    np.sum(cluster_labels == -1)
)

print(f"HDBSCAN clusters: {len(cluster_ids)}")
print(f"Noise topics: {noise_count}")
print(
    f"Noise topic share: "
    f"{noise_count / len(topic_names):.2%}"
)


# ============================================================
# 6. Export topic clustering details and cluster summaries
# ============================================================

topic_result = pd.DataFrame({
    '\u539f\u59cb\u4e3b\u9898': topic_names,
    '\u4ee3\u8868\u5b9a\u4e49': [
        representative_definitions[name]
        for name in topic_names
    ],
    '\u4e3b\u9898\u51fa\u73b0\u6b21\u6570': [
        len(definitions[name])
        for name in topic_names
    ],
    '\u805a\u7c7b\u7f16\u53f7': cluster_labels,
    '\u805a\u7c7b\u5f52\u5c5e\u5f3a\u5ea6': cluster_strength,
})

topic_result['\u805a\u7c7b\u72b6\u6001'] = np.where(
    topic_result['\u805a\u7c7b\u7f16\u53f7'].eq(-1),
    '\u566a\u58f0\u4e3b\u9898',
    '\u5df2\u805a\u7c7b',
)

topic_detail_path = safe_to_csv(
    topic_result,
    OUTPUT_DIR / 'HDBSCAN_\u4e3b\u9898\u805a\u7c7b\u660e\u7ec6.csv',
)

summary = (
    topic_result.loc[
        topic_result['\u805a\u7c7b\u7f16\u53f7'].ge(0)
    ]
    .groupby('\u805a\u7c7b\u7f16\u53f7', as_index=False)
    .agg(
        **{'\u4e3b\u9898\u6570': ('\u539f\u59cb\u4e3b\u9898', "size")},
        **{'\u4e3b\u9898\u51fa\u73b0\u603b\u6b21\u6570': ('\u4e3b\u9898\u51fa\u73b0\u6b21\u6570', "sum")},
        **{'\u5e73\u5747\u5f52\u5c5e\u5f3a\u5ea6': ('\u805a\u7c7b\u5f52\u5c5e\u5f3a\u5ea6', "mean")},
        **{'\u4e3b\u9898\u540d\u79f0': (
            '\u539f\u59cb\u4e3b\u9898',
            lambda values: '\uff1b'.join(values),
        )},
    )
    .sort_values(
        ['\u4e3b\u9898\u6570', '\u805a\u7c7b\u7f16\u53f7'],
        ascending=[False, True],
    )
)

summary_path = safe_to_csv(
    summary,
    OUTPUT_DIR / 'HDBSCAN_\u805a\u7c7b\u6c47\u603b.csv',
)

print(f"Topic clustering details: {topic_detail_path}")
print(f"Cluster summary: {summary_path}")


# ============================================================
# ============================================================
# 7. Remove unassigned and noise topics and export Louvain analysis data
#
# Each row = one patent record x one non-noise secondary topic
# Primary topic = HDBSCAN cluster ID
# Secondary topic = original TopicGPT topic name
# ============================================================

# Topic name to HDBSCAN membership strength
topic_to_strength = {
    name: float(strength)
    for name, strength in zip(
        topic_names,
        cluster_strength,
    )
}

louvain_rows = []

removed_none = 0
removed_all_noise = 0
removed_noise_topics = 0

with PATENT_FILE.open(
    "r",
    encoding="utf-8-sig",
    newline="",
) as f:

    reader = csv.DictReader(f)

    required_columns = {
        '\u7533\u8bf7\u53f7',
        '\u516c\u5f00\uff08\u516c\u544a\uff09\u53f7',
        '\u7533\u8bf7\u65e5',
        '\u5339\u914d\u7edf\u4e00\u884c\u4e1a',
        '\u4e3b\u9898\u540d\u79f0',
        '\u5f15\u8bc1\u4e13\u5229',
    }

    missing_columns = (
        required_columns - set(reader.fieldnames or [])
    )

    if missing_columns:
        raise ValueError(
            f"Missing patent table fields: {sorted(missing_columns)}"
        )

    for row in reader:
        # Original topic names; a patent may have multiple topics
        names = split_patent_topics(
            row.get('\u4e3b\u9898\u540d\u79f0')
        )

        # Exclude patents with None, null, or empty topics
        if not names:
            removed_none += 1
            continue

        unmatched = sorted(
            set(names) - topic_to_cluster.keys()
        )

        if unmatched:
            raise ValueError(
                f"Application number {row.get(_SOURCE_KEY_1, '')} topics"
                f" not found in clustering results: {unmatched}"
            )

        # Retain only topics with HDBSCAN ID >= 0
        valid_topics = []

        for name in names:
            cluster_id = int(
                topic_to_cluster[name]
            )

            if cluster_id == -1:
                removed_noise_topics += 1
            elif cluster_id >= 0:
                valid_topics.append(name)

        # Exclude patents whose topics are all noise
        if not valid_topics:
            removed_all_noise += 1
            continue

        application_date = (
            row.get('\u7533\u8bf7\u65e5') or ""
        ).strip()

        year_match = re.match(
            r"^(\d{4})",
            application_date,
        )

        application_year = (
            year_match.group(1)
            if year_match
            else ""
        )

        # Use one row for each valid secondary topic
        for name in valid_topics:
            cluster_id = int(
                topic_to_cluster[name]
            )

            louvain_rows.append({
                '\u7533\u8bf7\u53f7': (
                    row.get('\u7533\u8bf7\u53f7') or ""
                ).strip(),
                '\u516c\u5f00\uff08\u516c\u544a\uff09\u53f7': (
                    row.get('\u516c\u5f00\uff08\u516c\u544a\uff09\u53f7') or ""
                ).strip(),
                '\u7533\u8bf7\u65e5': application_date,
                '\u7533\u8bf7\u5e74\u4efd': application_year,
                '\u5339\u914d\u8bc1\u5238\u4ee3\u7801': (
                    row.get('\u5339\u914d\u8bc1\u5238\u4ee3\u7801') or ""
                ).strip(),
                '\u5339\u914d\u4f01\u4e1a\u6ce8\u518c\u540d\u79f0': (
                    row.get('\u5339\u914d\u4f01\u4e1a\u6ce8\u518c\u540d\u79f0')
                    or ""
                ).strip(),
                '\u5339\u914d\u7edf\u4e00\u884c\u4e1a': (
                    row.get('\u5339\u914d\u7edf\u4e00\u884c\u4e1a') or ""
                ).strip(),
                '\u4e00\u7ea7\u4e3b\u9898': cluster_id,
                '\u4e8c\u7ea7\u4e3b\u9898': name,
                '\u4e3b\u9898\u5f52\u5c5e\u5f3a\u5ea6': round(
                    topic_to_strength[name],
                    6,
                ),
                '\u5f15\u8bc1\u4e13\u5229': (
                    row.get('\u5f15\u8bc1\u4e13\u5229') or ""
                ).strip(),
                '\u88ab\u5f15\u8bc1\u4e13\u5229': (
                    row.get('\u88ab\u5f15\u8bc1\u4e13\u5229') or ""
                ).strip(),
                '\u5f15\u8bc1\u6b21\u6570': (
                    row.get('\u5f15\u8bc1\u6b21\u6570') or ""
                ).strip(),
                '\u88ab\u5f15\u8bc1\u6b21\u6570': (
                    row.get('\u88ab\u5f15\u8bc1\u6b21\u6570') or ""
                ).strip(),
            })

output_columns = [
    '\u7533\u8bf7\u53f7',
    '\u516c\u5f00\uff08\u516c\u544a\uff09\u53f7',
    '\u7533\u8bf7\u65e5',
    '\u7533\u8bf7\u5e74\u4efd',
    '\u5339\u914d\u8bc1\u5238\u4ee3\u7801',
    '\u5339\u914d\u4f01\u4e1a\u6ce8\u518c\u540d\u79f0',
    '\u5339\u914d\u7edf\u4e00\u884c\u4e1a',
    '\u4e00\u7ea7\u4e3b\u9898',
    '\u4e8c\u7ea7\u4e3b\u9898',
    '\u4e3b\u9898\u5f52\u5c5e\u5f3a\u5ea6',
    '\u5f15\u8bc1\u4e13\u5229',
    '\u88ab\u5f15\u8bc1\u4e13\u5229',
    '\u5f15\u8bc1\u6b21\u6570',
    '\u88ab\u5f15\u8bc1\u6b21\u6570',
]

louvain_result = pd.DataFrame(
    louvain_rows,
    columns=output_columns,
)

louvain_result_path = safe_to_csv(
    louvain_result,
    OUTPUT_DIR / 'Louvain \u5206\u6790\u6570\u636e.csv',
)

print(f"Excluded patent records without topics: {removed_none}")
print(f"Excluded patent records with only noise topics: {removed_all_noise}")
print(f"Excluded noise topic matches: {removed_noise_topics}")
print(f"Exported patent-topic records: {len(louvain_result)}")
print(
    'Unique application numbers: '
    f"{louvain_result[_SOURCE_KEY_1].nunique()}"
)
print(
    'Primary topics involved: '
    f"{louvain_result[_SOURCE_KEY_2].nunique()}"
)
print(
    'Secondary topics involved: '
    f"{louvain_result[_SOURCE_KEY_3].nunique()}"
)
print(f"Louvain analysis data: {louvain_result_path}")

# ============================================================
# 8. Plot topic clustering network and membership strengths
# ============================================================

if not cluster_ids:
    print('No valid clusters; skipping cluster network plot.')

else:
    n_topics = len(topic_names)

    if n_topics < 7:
        raise ValueError(
            'Too few topics for the current t-SNE plotting parameters.'
        )

    # Two-dimensional coordinates are for visualization only;
    # HDBSCAN clustering still uses the preceding distance matrix.
    perplexity = min(
        30,
        max(5, (n_topics - 1) // 3),
    )

    coordinates = TSNE(
        n_components=2,
        metric="precomputed",
        init="random",
        perplexity=perplexity,
        random_state=RANDOM_STATE,
        learning_rate="auto",
    ).fit_transform(distance_matrix)

    # Generate colors for different clusters
    hues = np.linspace(
        0,
        1,
        len(cluster_ids),
        endpoint=False,
    )

    palette = {
        cluster_id: tuple(
            hsv_to_rgb((hue, 0.75, 0.85))
        )
        for cluster_id, hue
        in zip(cluster_ids, hues)
    }

    # Plot a minimum spanning tree based on inter-topic distances
    # These edges do not represent patent citations or causal relationships.
    tree = minimum_spanning_tree(
        distance_matrix
    ).tocoo()

    segments = [
        [
            coordinates[i],
            coordinates[j],
        ]
        for i, j
        in zip(tree.row, tree.col)
    ]

    fig = plt.figure(
        figsize=(16, 11),
        layout="constrained",
    )

    grid = fig.add_gridspec(
        nrows=2,
        ncols=1,
        height_ratios=[3.2, 1],
    )

    ax_network = fig.add_subplot(grid[0])
    ax_strength = fig.add_subplot(grid[1])

    # Upper panel: topic network
    ax_network.add_collection(
        LineCollection(
            segments,
            colors="#AAB3BD",
            linewidths=0.45,
            alpha=0.38,
            zorder=1,
        )
    )

    noise_mask = cluster_labels == -1

    if noise_mask.any():
        ax_network.scatter(
            coordinates[noise_mask, 0],
            coordinates[noise_mask, 1],
            s=13,
            c="#B8BEC5",
            alpha=0.55,
            linewidths=0,
            zorder=2,
        )

    for cluster_id in cluster_ids:
        mask = (
            cluster_labels == cluster_id
        )

        color = palette[cluster_id]

        ax_network.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            s=24 + 45 * cluster_strength[mask],
            color=color,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.25,
            zorder=3,
        )

        # Label cluster IDs
        center = np.median(
            coordinates[mask],
            axis=0,
        )

        ax_network.text(
            center[0],
            center[1],
            str(cluster_id),
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="black",
            bbox={
                "boxstyle": "circle,pad=0.25",
                "facecolor": "white",
                "edgecolor": color,
                "linewidth": 1.2,
                "alpha": 0.9,
            },
            zorder=4,
        )

    ax_network.autoscale()
    ax_network.margins(0.07)

    ax_network.set_title(
        "HDBSCAN Topic Clusters "
        "and Similarity Network",
        fontsize=16,
    )
    ax_network.set_xlabel(
        "t-SNE dimension 1"
    )
    ax_network.set_ylabel(
        "t-SNE dimension 2"
    )
    ax_network.spines[
        ["top", "right"]
    ].set_visible(False)

    # Lower panel: topic membership strengths by cluster
    bar_values = []
    bar_colors = []
    cluster_centers = []
    cluster_tick_labels = []
    boundaries = []

    current_position = 0

    for cluster_id in cluster_ids:
        values = np.sort(
            cluster_strength[
                cluster_labels == cluster_id
            ]
        )

        bar_values.extend(values)
        bar_colors.extend(
            [palette[cluster_id]] * len(values)
        )

        cluster_centers.append(
            current_position
            + (len(values) - 1) / 2
        )
        cluster_tick_labels.append(
            str(cluster_id)
        )

        current_position += len(values)
        boundaries.append(
            current_position - 0.5
        )

    ax_strength.bar(
        np.arange(len(bar_values)),
        bar_values,
        width=1,
        color=bar_colors,
        edgecolor="none",
    )

    for boundary in boundaries[:-1]:
        ax_strength.axvline(
            boundary,
            color="#D8DEE5",
            linewidth=0.55,
        )

    ax_strength.set_xticks(
        cluster_centers,
        cluster_tick_labels,
    )
    ax_strength.tick_params(
        axis="x",
        labelsize=7,
    )

    ax_strength.set_ylim(0, 1.05)
    ax_strength.set_xlabel(
        "Cluster ID"
    )
    ax_strength.set_ylabel(
        "Membership strength"
    )
    ax_strength.set_title(
        "Topic Membership Strength "
        f"(clustered topics: {len(bar_values)}; "
        f"noise topics: {noise_count})",
        fontsize=12,
    )
    ax_strength.grid(
        axis="y",
        linestyle="--",
        alpha=0.25,
    )
    ax_strength.spines[
        ["top", "right"]
    ].set_visible(False)

    svg_path = OUTPUT_DIR / 'HDBSCAN_\u4e3b\u9898\u805a\u7c7b\u7f51\u7edc\u4e0e\u5f52\u5c5e\u5f3a\u5ea6.svg'
    png_path = OUTPUT_DIR / 'HDBSCAN_\u4e3b\u9898\u805a\u7c7b\u7f51\u7edc\u4e0e\u5f52\u5c5e\u5f3a\u5ea6.png'
    pdf_path = OUTPUT_DIR / 'HDBSCAN_\u4e3b\u9898\u805a\u7c7b\u7f51\u7edc\u4e0e\u5f52\u5c5e\u5f3a\u5ea6.pdf'

    fig.savefig(
        svg_path,
        format="svg",
        bbox_inches="tight",
    )

    fig.savefig(
        png_path,
        format="png",
        dpi=600,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf_path,
        format="pdf",
        dpi=600,
        bbox_inches="tight",
    )

    plt.show()
    plt.close(fig)

    print(f"SVG figure: {svg_path}")
    print(f"PNG figure (600 DPI): {png_path}")
    print(f"PDF figure: {pdf_path}")

print('All processing completed.')