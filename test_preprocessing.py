from src.preprocessing import (
    load_data,
    clean_data,
    transform_to_basket,
    transform_to_list_format,
    add_time_labels
)

from src.apriori_engine import (
    generate_frequent_itemsets,
    generate_association_rules,
    save_rules_to_csv
)

# Load and preprocess data
df = load_data("data/transactions.csv")
print("✅ Loaded data:", df.shape)

df_clean = clean_data(df)
print("✅ Cleaned data:", df_clean.shape)

# Convert to one-hot encoded basket
basket = transform_to_basket(df_clean)
print("✅ Basket format shape:", basket.shape)
print(basket.head())

# Convert to list of lists
basket_list = transform_to_list_format(df_clean)
print("✅ Sample basket list:", basket_list[:3])

# Optional: Time labeling if 'InvoiceDate' column exists
if 'InvoiceDate' in df_clean.columns:
    df_labeled = add_time_labels(df_clean)
    print("✅ Time labels added. Sample:")
    print(df_labeled[['InvoiceDate', 'TimeOfDay']].head())
else:
    print("⚠️ Skipped time labeling (no InvoiceDate column found)")

# Run Apriori
frequent_itemsets = generate_frequent_itemsets(basket, min_support=0.03)
print("✅ Frequent itemsets created:", frequent_itemsets.shape)

# Generate association rules
rules = generate_association_rules(frequent_itemsets, metric="confidence", min_threshold=0.3)
print("✅ Rules generated:", rules.shape)
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head())

# Export rules
save_rules_to_csv(rules)
