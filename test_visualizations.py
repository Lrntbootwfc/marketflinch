# test_visualization.py

from src.apriori_engine import generate_frequent_itemsets, generate_association_rules
from src.preprocessing import load_data, clean_data, transform_to_basket
from src.visualizations import plot_top_items, plot_rules

df = load_data("data/transactions.csv")
df_clean = clean_data(df)
basket = transform_to_basket(df_clean)

frequent_itemsets = generate_frequent_itemsets(basket, min_support=0.03)
rules = generate_association_rules(frequent_itemsets, metric="confidence", min_threshold=0.3)

# Show visualizations
plot_top_items(frequent_itemsets, top_n=5)
plot_rules(rules, metric="lift", top_n=5)
