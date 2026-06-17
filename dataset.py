import pandas as pd
import os
from sklearn.model_selection import train_test_split

def cargar_datos():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ruta = os.path.join(base_dir, 'SpearPhishMX_dataset_publico.csv')
    df = pd.read_csv(ruta, sep=';', encoding='utf-8')
    df = df.dropna(subset=['asunto', 'etiqueta'])
    X = df['asunto']
    y = df['etiqueta']
    return train_test_split(X, y, test_size=0.2, random_state=42)
