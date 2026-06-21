import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import community as community_louvain

# ==========================
# LOAD DATASET
# ==========================

df = pd.read_csv("data/connections.csv")

# ==========================
# CREATE GRAPH
# ==========================

G = nx.from_pandas_edgelist(
    df,
    source="Source",
    target="Target"
)

# ==========================
# NETWORK STATISTICS
# ==========================

print("\n===== NETWORK STATISTICS =====")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

# ==========================
# CONNECTIONS OF EACH PERSON
# ==========================

print("\n===== CONNECTIONS OF EACH PERSON =====")

for person in G.nodes():
    print(f"{person} has {G.degree(person)} connections")

# ==========================
# DEGREE CENTRALITY
# ==========================

print("\n===== DEGREE CENTRALITY =====")

degree_centrality = nx.degree_centrality(G)

for node, score in sorted(
        degree_centrality.items(),
        key=lambda x: x[1],
        reverse=True):
    print(f"{node}: {score:.3f}")

# ==========================
# BETWEENNESS CENTRALITY
# ==========================

print("\n===== BETWEENNESS CENTRALITY =====")

betweenness = nx.betweenness_centrality(G)

for node, score in sorted(
        betweenness.items(),
        key=lambda x: x[1],
        reverse=True):
    print(f"{node}: {score:.3f}")

# ==========================
# COMMUNITY DETECTION
# ==========================

print("\n===== COMMUNITIES =====")

partition = community_louvain.best_partition(G)

for node, community_id in partition.items():
    print(f"{node} -> Community {community_id}")

# ==========================
# VISUALIZATION
# ==========================

node_sizes = []
node_colors = []

for node in G.nodes():

    score = betweenness[node]

    # Node size based on influence
    node_sizes.append(1500 + score * 10000)

    # Community-based colors
    community_id = partition[node]

    if community_id == 0:
        node_colors.append("red")
    elif community_id == 1:
        node_colors.append("orange")
    elif community_id == 2:
        node_colors.append("lightblue")
    elif community_id == 3:
        node_colors.append("green")
    else:
        node_colors.append("purple")

# Graph Layout
plt.figure(figsize=(10, 8))

pos = nx.spring_layout(G, seed=42)

nx.draw(
    G,
    pos,
    with_labels=True,
    node_size=node_sizes,
    node_color=node_colors,
    font_size=12,
    font_weight="bold",
    edge_color="gray",
    width=2
)

plt.title("Social Network Analysis - Community Detection")

plt.axis("off")

plt.savefig("output/network_graph.png", dpi=300)

plt.show()