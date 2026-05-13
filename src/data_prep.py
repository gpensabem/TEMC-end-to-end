import pandas as pd
import numpy as np

"""
funções escaláveis para preparar os dados 

tudo que for preparação de dados (limpar, remover outliers, normalizar, fica aqui)
"""

def load_data(file_path):
    """
    aqui definimos a função para carregar o arquivo
    """
    try:
        return pd.read_csv(file_path)
    except:
        raise ValueError("nao foi possivel carregar modelo")

def clean_data(df):
    df = df.drop_duplicates()

    cols_to_drop = ['date', 'WeekStatus','Day_of_week', 'Load_Type']
    df = df.drop(columns = [c for c in cols_to_drop if c in df.columns])
    return df

def handle_outliers_iqr(df, columns):
    df_clean = df.copy()
    for col in columns:
        print(col, df_clean[col].dtype)


    for col in columns:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR  # corrigido

        df_clean = df_clean[
            (df_clean[col] >= lower_bound) & 
            (df_clean[col] <= upper_bound)
        ]

  
    return df_clean

def split_features_target(df, target_col):
    X = df.drop(columns=[target_col])
    y = df[target_col]

    return X, y