# preprocessing.py
import pandas as pd

def load_data(filepath):
    df = pd.read_csv(filepath, encoding='ISO-8859-1')
    return df

def clean_data(df):
    df.columns = df.columns.str.strip().str.lower()

    if 'description' in df.columns:
        df.rename(columns={'description': 'itemdescription'}, inplace=True)

    if 'customerid' in df.columns:
        df.rename(columns={'customerid': 'member_number'}, inplace=True)

    df.dropna(subset=['member_number', 'itemdescription'], inplace=True)

    df['itemdescription'] = df['itemdescription'].str.strip().str.lower()
    df['member_number'] = df['member_number'].astype(str)

    return df

def transform_to_basket(df):
    basket = (df.groupby(['member_number', 'itemdescription'])['itemdescription']
                .count().unstack().reset_index().fillna(0).set_index('member_number'))
    basket = basket.applymap(lambda x: 1 if x > 0 else 0)
    return basket

def transform_to_list_format(df, basket_column='member_number', item_column='itemdescription'):
    grouped = df.groupby(basket_column)[item_column].apply(list)
    return grouped.tolist()

def add_time_labels(df, datetime_column='transactiondatetime'):
    if datetime_column not in df.columns:
        raise ValueError(f"❌ The specified datetime column '{datetime_column}' was not found in the DataFrame.")

    try:
        df[datetime_column] = pd.to_datetime(df[datetime_column], errors='coerce')
        df = df.dropna(subset=[datetime_column])
        df['timelabel'] = df[datetime_column].dt.hour.apply(assign_time_label)
        df['transactiondatetime'] = df[datetime_column]  # normalize name
        return df
    except Exception as e:
        raise ValueError(f"❌ Error in datetime parsing: {e}")

def assign_time_label(hour):
    if 5 <= hour < 12:
        return 'Morning'
    elif 12 <= hour < 17:
        return 'Afternoon'
    elif 17 <= hour < 21:
        return 'Evening'
    else:
        return 'Night'
