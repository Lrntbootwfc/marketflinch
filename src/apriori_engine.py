import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

def generate_frequent_itemsets(basket_df, min_support=0.0001, use_colnames=True):
    """
    Generate frequent itemsets using the Apriori algorithm.

    Parameters:
    - basket_df: one-hot encoded DataFrame
    - min_support: minimum support threshold
    - use_colnames: whether to show item names in output

    Returns:
    - DataFrame of frequent itemsets
    """
    
    if basket_df.empty or basket_df.shape[1] == 0:
        print("⚠️ Empty basket data — no frequent itemsets can be generated.")
        return pd.DataFrame()
        
    frequent_itemsets = apriori(
        basket_df, 
        min_support=min_support, 
        use_colnames=use_colnames,
        low_memory=True
    )
    frequent_itemsets.sort_values(by='support', ascending=False, inplace=True)
    return frequent_itemsets


def generate_association_rules(frequent_itemsets, metric="lift", min_threshold=1.0):
    """
    Generate association rules from frequent itemsets.

    Parameters:
    - frequent_itemsets: result from generate_frequent_itemsets()
    - metric: "confidence", "lift", "leverage", or "conviction"
    - min_threshold: minimum value for selected metric

    Returns:
    - DataFrame of association rules
    """
    if frequent_itemsets.empty:
        print("⚠️ No frequent itemsets found — skipping rule generation.")
        return pd.DataFrame()
    
    rules = association_rules(
        frequent_itemsets, 
        metric=metric, 
        min_threshold=min_threshold
    )
    if rules.empty:
        print("⚠️ No association rules generated.")
        return pd.DataFrame()
    
    rules.sort_values(by=metric, ascending=False, inplace=True)
    return rules


def save_rules_to_csv(rules_df, filepath="outputs/rules_export.csv"):
    """
    Save the generated association rules to a CSV file.

    Parameters:
    - rules_df: DataFrame of association rules
    - filepath: where to save the CSV
    """
    if rules_df.empty:
        print("⚠️ No rules to save.")
        return
    
    rules_df.to_csv(filepath, index=False)
    print(f"✅ Rules saved to: {filepath}")
