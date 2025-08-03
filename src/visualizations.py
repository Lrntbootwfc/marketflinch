# src/visualizations.py

import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import streamlit as st

# Modern Seaborn Theme
sns.set_theme(style="whitegrid")

def plot_top_items(frequent_itemsets, top_n=10):
    one_itemsets = frequent_itemsets[frequent_itemsets['itemsets'].apply(lambda x: len(x) == 1)]
    one_itemsets = one_itemsets.sort_values(by='support', ascending=False).head(top_n)

    items = one_itemsets['itemsets'].apply(lambda x: list(x)[0])
    support = one_itemsets['support']

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=support, y=items, palette='crest', ax=ax)
    ax.set_title(f"Top {top_n} Frequent Items", fontsize=13, fontweight='bold')
    ax.set_xlabel("Support", fontsize=11)
    ax.set_ylabel("Items", fontsize=11)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def plot_rules(rules, metric='lift', top_n=10):
    top_rules = rules.sort_values(by=metric, ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    sns.barplot(
        x=top_rules[metric],
        y=top_rules['antecedents'].astype(str) + " → " + top_rules['consequents'].astype(str),
        palette='flare',
        ax=ax
    )
    ax.set_title(f"Top {top_n} Association Rules by {metric.title()}", fontsize=13, fontweight='bold')
    ax.set_xlabel(metric.title(), fontsize=11)
    ax.set_ylabel("Rule", fontsize=11)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def show_top_items(basket, n=10):
    item_sums = basket.sum().sort_values(ascending=False).head(n)
    fig, ax = plt.subplots(figsize=(6, 4))
    item_sums.plot(kind='bar', color=sns.color_palette("mako", n_colors=n), ax=ax)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_xlabel("Items", fontsize=11)
    ax.set_title(f"Top {n} Most Frequent Items", fontsize=13, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def plot_network_graph(rules):
    G = nx.DiGraph()
    for _, row in rules.iterrows():
        for ant in row['antecedents']:
            for cons in row['consequents']:
                G.add_edge(ant, cons, weight=row['lift'])

    fig = plt.figure(figsize=(7, 5))
    pos = nx.spring_layout(G, k=0.6, seed=42)
    nx.draw(
        G, pos, with_labels=True,
        node_size=1200, node_color=sns.color_palette("light:#5A9", as_cmap=True)(0.6),
        font_size=9, edge_color="gray", font_weight='bold'
    )
    plt.title("Association Rules Network Graph", fontsize=13, fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def plot_time_of_day_comparison(freq_itemsets_by_time):
    time_labels = []
    counts = []

    for time_block, df in freq_itemsets_by_time.items():
        time_labels.append(time_block)
        counts.append(len(df))

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=time_labels, y=counts, palette="pastel", ax=ax)
    ax.set_title("Frequent Itemsets by Time of Day", fontsize=13, fontweight='bold')
    ax.set_xlabel("Time of Day", fontsize=11)
    ax.set_ylabel("Itemsets Count", fontsize=11)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def show_bundle_recommendations(bundle_df, item):
    if bundle_df.empty:
        st.warning(f"No strong bundle recommendations for '{item}'")
        return

    st.subheader(f"🧺 Recommended Items if Buying: **{item}**")
    for _, row in bundle_df.iterrows():
        st.markdown(
            f"- **{', '.join(row['consequents'])}** "
            f"(Confidence: `{row['confidence']:.2f}` | Lift: `{row['lift']:.2f}`)"
        )
