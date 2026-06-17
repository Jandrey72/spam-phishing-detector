from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from dataset import cargar_datos

def entrenar_modelos():
    X_train, X_test, y_train, y_test = cargar_datos()
    vectorizer = CountVectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    modelos = {
        'Naive Bayes': MultinomialNB(),
        'Regresion Logistica': LogisticRegression(max_iter=1000),
        'KNN': KNeighborsClassifier(n_neighbors=3)
    }

    resultados = {}
    for nombre, modelo in modelos.items():
        modelo.fit(X_train_vec, y_train)
        y_pred = modelo.predict(X_test_vec)
        resultados[nombre] = {
            'modelo': modelo,
            'accuracy': accuracy_score(y_test, y_pred),
            'reporte': classification_report(y_test, y_pred)
        }

    return vectorizer, resultados  # ✅ fuera del for 