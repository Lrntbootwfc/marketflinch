import pandas as pd

def load_data(filepath):
    """
    Load dataset from a CSV file.
    """
    df = pd.read_csv(filepath, encoding='ISO-8859-1')
    return df


def clean_data(df):
    """
    Clean the raw retail dataset:
    - Drops rows with missing InvoiceNo or Description
    - Removes cancelled orders (InvoiceNo starting with 'C')
    - Strips and lowers text in Description
    - Drops duplicates
    """
    df = df.dropna(subset=['InvoiceNo', 'Description'])
    df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
    df['Description'] = df['Description'].str.strip().str.lower()
    df.drop_duplicates(inplace=True)
    return df


def transform_to_basket(df, basket_column='InvoiceNo', item_column='Description'):
    """
    Transform the cleaned data into a one-hot encoded basket format suitable for Apriori.
    """
    basket = df.groupby([basket_column, item_column]).size().unstack(fill_value=0)
    basket = basket.applymap(lambda x: 1 if x > 0 else 0)
    return basket


def transform_to_list_format(df, basket_column='InvoiceNo', item_column='Description'):
    """
    Transform the cleaned data into a list of lists format.
    Useful for other algorithms or custom pattern mining.
    """
    grouped = df.groupby(basket_column)[item_column].apply(list)
    return grouped.tolist()


def add_time_labels(df, timestamp_column='InvoiceDate'):
    """
    Add a 'TimeOfDay' column to categorize transactions as Morning, Afternoon, Evening, Night.
    """
    df[timestamp_column] = pd.to_datetime(df[timestamp_column])
    df['TimeOfDay'] = df[timestamp_column].dt.hour.apply(
        lambda x: 'Morning' if 6 <= x < 12 
        else'Afternoon' if 12 <= x < 18 
        else'Evening' if 18 <= x <= 23 
        else'Night'
    )
    return df
