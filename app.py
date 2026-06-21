import streamlit as st
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import community as community_louvain

# ==========================
# PAGE CONFIG
# ==========================

st.set_page_config(
    page_title="Social Network Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Social Network Analysis System")
st.markdown("Upload a CSV file containing Source and Target columns.")

# ==========================
# FILE UPLOAD
# ==========================

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    # ==========================
    # READ DATA
    # ==========================

    df = pd.read_csv(uploaded_file)

    st.subheader("📄 Dataset Preview")
    st.dataframe(df)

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

    st.subheader("📈 Network Statistics")

    col1, col2 = st.columns(2)

    col1.metric("Nodes", G.number_of_nodes())
    col2.metric("Edges", G.number_of_edges())

    # ==========================
    # DEGREE CENTRALITY
    # ==========================

    degree = nx.degree_centrality(G)

    degree_df = pd.DataFrame(
        degree.items(),
        columns=["Person", "Degree Centrality"]
    )

    degree_df = degree_df.sort_values(
        by="Degree Centrality",
        ascending=False
    )

    st.subheader("⭐ Degree Centrality")

    st.dataframe(
        degree_df,
        use_container_width=True
    )

    # ==========================
    # BETWEENNESS CENTRALITY
    # ==========================

    betweenness = nx.betweenness_centrality(G)

    bet_df = pd.DataFrame(
        betweenness.items(),
        columns=["Person", "Betweenness Centrality"]
    )

    bet_df = bet_df.sort_values(
        by="Betweenness Centrality",
        ascending=False
    )

    st.subheader("🔥 Influencer Detection")

    st.dataframe(
        bet_df,
        use_container_width=True
    )

    # ==========================
    # TOP INFLUENCER
    # ==========================

    top_person = bet_df.iloc[0]["Person"]
    top_score = bet_df.iloc[0]["Betweenness Centrality"]

    st.success(
        f"🏆 Top Influencer: {top_person} "
        f"(Score: {top_score:.3f})"
    )

    # ==========================
    # COMMUNITY DETECTION
    # ==========================

    partition = community_louvain.best_partition(G)

    community_df = pd.DataFrame(
        partition.items(),
        columns=["Person", "Community"]
    )

    st.subheader("👥 Community Detection")

    st.dataframe(
        community_df,
        use_container_width=True
    )

    # ==========================
    # NETWORK GRAPH
    # ==========================

    st.subheader("🌐 Social Network Graph")

    node_sizes = []
    node_colors = []

    color_map = [
        "red",
        "orange",
        "lightblue",
        "green",
        "purple",
        "pink",
        "yellow"
    ]

    for node in G.nodes():

        node_sizes.append(
            1500 + betweenness[node] * 10000
        )

        community_id = partition[node]

        node_colors.append(
            color_map[
                community_id % len(color_map)
            ]
        )

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    pos = nx.spring_layout(
        G,
        seed=42
    )

    nx.draw(
        G,
        pos,
        with_labels=True,
        node_size=node_sizes,
        node_color=node_colors,
        edge_color="gray",
        font_size=12,
        font_weight="bold",
        width=2,
        ax=ax
    )

    ax.set_title(
        "Social Network Analysis Graph"
    )

    st.pyplot(fig)

else:
    st.info(
        "⬆️ Upload a CSV file to begin analysis."
    )