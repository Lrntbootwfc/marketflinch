
# app.py
# app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from streamlit_extras.metric_cards import style_metric_cards
from src.preprocessing import clean_data, add_time_labels, transform_to_basket
from src.apriori_engine import generate_frequent_itemsets, generate_association_rules
from src.visualizations import show_top_items, plot_network_graph, plot_top_items, plot_rules

st.set_page_config(page_title="Market Basket Analyst", layout="wide", page_icon="🛍️")

with st.container():
    st.markdown("""
    <h1 style='color:#1f77b4;'>🛒 Market Basket Analyst</h1>
    <h4 style='color:#555;'>Uncover patterns. Boost sales. Make data-driven decisions.</h4>
    """, unsafe_allow_html=True)

uploaded_file = st.file_uploader("📂 Upload transaction dataset", type=["csv", "xlsx"])

if uploaded_file:
    try:
        if uploaded_file.name.endswith(".xlsx"):
            df = pd.read_excel(uploaded_file)
        else:
            df = pd.read_csv(uploaded_file)

        df.columns = df.columns.str.strip().str.lower()
        st.subheader("🔍 Raw Data Preview")
        st.dataframe(df.head(), use_container_width=True)
        st.markdown(f"✅ **Detected Columns:** `{', '.join(df.columns)}`")

        required_cols = {'member_number', 'itemdescription'}
        if required_cols.issubset(df.columns):
            df_clean = clean_data(df)

            datetime_candidates = [col for col in df_clean.columns if 'date' in col or 'time' in col]
            datetime_col = None
            for col in datetime_candidates:
                try:
                    parsed = pd.to_datetime(df_clean[col], errors='coerce')
                    if parsed.notna().sum() >= len(parsed) * 0.6:
                        df_clean[col] = parsed
                        datetime_col = col
                        break
                except Exception:
                    continue

            if datetime_col:
                st.success(f"✅ Detected datetime column: {datetime_col}")
                try:
                    df_clean = add_time_labels(df_clean, datetime_column=datetime_col)
                    st.subheader("🕒 Time Labels")
                    st.dataframe(df_clean[[datetime_col, 'timelabel']].drop_duplicates().head(), use_container_width=True)

                    st.subheader("📈 Time of Day Purchase Distribution")
                    time_counts = df_clean['timelabel'].value_counts()
                    fig, ax = plt.subplots()
                    time_counts.plot(kind='bar', ax=ax, color='orange')
                    ax.set_title("🕐 Transactions by Time of Day")
                    ax.set_ylabel("Number of Transactions")
                    st.pyplot(fig)
                except Exception as e:
                    st.warning(f"⚠️ Could not process datetime column: {e}")
            else:
                st.warning("⚠️ No suitable datetime column found. Time labels won't be added.")

            st.subheader("🧼 Cleaned Data Sample")
            st.dataframe(df_clean.head(), use_container_width=True)

            basket = transform_to_basket(df_clean)
            st.subheader("🧺 Basket Format Preview")
            st.dataframe(basket.head(), use_container_width=True)

            if basket.empty:
                st.error("🚫 Basket is empty. Please check your data or column names.")
            else:
                st.sidebar.header("🛠️ Configuration")
                min_support = st.sidebar.slider("Min Support", 0.01, 1.0, 0.05)
                min_conf = st.sidebar.slider("Min Confidence", 0.1, 1.0, 0.5)
                top_n = st.sidebar.slider("Top N Frequent Items / Rules", 5, 20, 10)
                metric = st.sidebar.selectbox("Select Metric for Rule Plot", ['lift', 'confidence', 'support'])

                if st.sidebar.button("🚀 Run Apriori"):
                    frequent_itemsets = generate_frequent_itemsets(basket, min_support)
                    if frequent_itemsets.empty:
                        st.error("❌ No frequent itemsets found. Try lowering support.")
                    else:
                        st.subheader("✅ Frequent Itemsets")
                        st.dataframe(frequent_itemsets, use_container_width=True)

                        rules = generate_association_rules(frequent_itemsets, min_threshold=min_conf)
                        st.subheader("📋 Association Rules")
                        st.dataframe(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']], use_container_width=True)

                        st.subheader("🎁 Bundle Recommendations")
                        bundle_rules = rules[rules['consequents'].apply(lambda x: len(x) > 1)]
                        high_lift_rules = rules[rules['lift'] > 1.5]

                        if not bundle_rules.empty:
                            st.markdown("**🔗 Multi-item Bundles:**")
                            st.dataframe(bundle_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']], use_container_width=True)
                        else:
                            st.info("No multi-item bundles found. Try lowering min confidence or support.")

                        if not high_lift_rules.empty:
                            st.markdown("**🔥 High-Lift Cross-Sell Opportunities:**")
                            st.dataframe(high_lift_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']], use_container_width=True)
                        else:
                            st.info("No high-lift rules detected.")

                        st.subheader("📊 Top Frequent Items")
                        plot_top_items(frequent_itemsets, top_n=top_n)

                        st.subheader(f"📈 Top Rules by {metric.title()}")
                        plot_rules(rules, metric=metric, top_n=top_n)

                        st.subheader("🔗 Rules Network Graph")
                        plot_network_graph(rules)

                        csv = rules.to_csv(index=False).encode('utf-8')
                        st.download_button("⬇️ Download Rules CSV", csv, "association_rules.csv", "text/csv")

                        st.subheader("💡 Business Insights")
                        st.markdown("""
                        <ul>
                        <li><b>Product Placement</b>: Place frequently co-purchased items together (e.g., near checkout).</li>
                        <li><b>Bundling</b>: Offer discounts on commonly grouped items (bundle rules).</li>
                        <li><b>Cross-Selling</b>: Recommend high-lift or high-confidence consequents during checkout.</li>
                        <li><b>Time Targeting</b>: Use time-label insights to offer discounts during peak/off-peak hours.</li>
                        </ul>
                        """, unsafe_allow_html=True)

        else:
            st.error(f"❌ Missing required columns: {required_cols - set(df.columns)}")

    except Exception as e:
        st.error(f"❌ Error loading file: {e}")
else:
    st.info("📂 Please upload a dataset to proceed.")
