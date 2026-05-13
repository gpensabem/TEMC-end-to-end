from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor

def get_processing_pipeline(num_cols, cat_cols):
    """
    aqui ficam os procedimentos par transformar colunas e aplicar o minmaxscaler e labelencoder
    """

    preprocessing = ColumnTransformer(
        transformers=[
            ('num', MinMaxScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
        ],
        remainder='drop'
    )
    return preprocessing

def create_full_pipeline(model_type, params, num_cols, cat_cols):
    """
    une o preprocessametno com o estimador
    isso que será salvo no mlflow
    """

    #carrega o preprocessador
    preprocessor = get_processing_pipeline(num_cols, cat_cols)


    if model_type == 'xgboost':
        model = XGBRegressor(**params)
    elif model_type == 'random_forest':
        model = RandomForestRegressor(**params)
    else:
        raise ValueError(f'Modelo {model_type} não suportado')
    
    full_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', model)
    ])

    return full_pipeline