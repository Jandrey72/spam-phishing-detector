import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import pandas as pd
import os

def grafica_accuracy(resultados):
    nombres = list(resultados.keys())
    accuracies = [resultados[n]['accuracy'] for n in nombres]

    plt.figure(figsize=(8, 5))
    plt.bar(nombres, accuracies, color=['blue', 'green', 'orange'])
    plt.title("Comparacion de Accuracy por Modelo")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.show()

def grafica_confusion(resultados, vectorizer, X_test, y_test):
    for nombre, datos in resultados.items():
        modelo = datos['modelo']
        X_test_vec = vectorizer.transform(X_test)
        y_pred = modelo.predict(X_test_vec)

        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=["Legitimo", "Spam"])

        disp.plot()
        plt.title(f"Matriz de Confusion - {nombre}")
        plt.show()

def grafica_distribucion():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ruta = os.path.join(base_dir, 'SpearPhishMX_dataset_publico.csv')
    df = pd.read_csv(ruta, sep=';', encoding='utf-8')
    df = df.dropna(subset=['etiqueta'])

    conteo = df['etiqueta'].value_counts()
    etiquetas = ['Legitimo', 'Spam']
    colores = ['green', 'red']

    plt.figure(figsize=(6, 6))
    plt.pie(conteo, labels=etiquetas, colors=colores, autopct='%1.1f%%')
    plt.title("Distribucion del Dataset")
    plt.show()
    