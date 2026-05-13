import pandas as pd
from src.data_prep import clean_data

def test_clean_data_removes_duplicates():
    # Criamos um dado "fake" com duplicata
    df = pd.DataFrame({'id': [1, 1], 'val': [10, 10]})
    df_cleaned = clean_data(df)
    
    assert len(df_cleaned) == 1  # Esperamos que reste apenas 1 linha