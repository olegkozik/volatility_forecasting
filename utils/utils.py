import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

def read_csv(path):
    df = pd.read_csv(path)
    df.set_index('ts', inplace=True)
    df.index = pd.to_datetime(df.index, format='mixed')
    return df

def numeric_columns(X):
    return [col for col in X.columns if not col.startswith('dow_')]

def make_preprocessor():
    return ColumnTransformer([('scale', StandardScaler(), numeric_columns)], remainder='passthrough')
