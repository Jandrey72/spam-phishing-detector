import tkinter as tk
from tkinter import messagebox, scrolledtext
from modelo import entrenar_modelos
from graficas import grafica_accuracy, grafica_confusion, grafica_distribucion
from dataset import cargar_datos
X_train, X_test, y_train, y_test = cargar_datos()

vectorizer, resultados = entrenar_modelos()

def predecir():
    texto = entry_texto.get("1.0", tk.END).strip()
    if not texto:
        messagebox.showwarning("Aviso", "Escribe un correo para analizar")
        return

    modelo_nombre = opcion_modelo.get()
    modelo = resultados[modelo_nombre]['modelo']
    texto_vec = vectorizer.transform([texto])
    prediccion = modelo.predict(texto_vec)[0]

    if prediccion == 1:
        resultado_label.config(text="⚠️ SPAM / PHISHING", fg="red")
    else:
        resultado_label.config(text="✅ LEGÍTIMO", fg="green")

    accuracy = resultados[modelo_nombre]['accuracy']
    reporte = resultados[modelo_nombre]['reporte']
    texto_reporte.delete("1.0", tk.END)
    texto_reporte.insert(tk.END, f"Accuracy: {accuracy:.2%}\n\n{reporte}")

ventana = tk.Tk()
ventana.title("Detector de Spam y Phishing")
ventana.geometry("600x700")

tk.Label(ventana, text="Escribe o pega el correo aquí:").pack(pady=5)
entry_texto = tk.Text(ventana, height=8, width=60)
entry_texto.pack(pady=5)

tk.Label(ventana, text="Selecciona el modelo:").pack(pady=5)
opcion_modelo = tk.StringVar(ventana)
opcion_modelo.set("Naive Bayes")
menu = tk.OptionMenu(ventana, opcion_modelo, "Naive Bayes", "Regresion Logistica", "KNN")
menu.pack(pady=5)

tk.Button(ventana, text="Analizar correo", command=predecir).pack(pady=10)

resultado_label = tk.Label(ventana, text="Resultado: ", font=("Arial", 14, "bold"))
resultado_label.pack(pady=5)

tk.Label(ventana, text="Reporte del modelo:").pack(pady=5)
texto_reporte = scrolledtext.ScrolledText(ventana, height=10, width=70)
texto_reporte.pack(pady=5)
tk.Label(ventana, text="Graficas:").pack(pady=5)
tk.Button(ventana, text="Accuracy por Modelo", command=lambda: grafica_accuracy(resultados)).pack(pady=3)
tk.Button(ventana, text="Matriz de Confusion", command=lambda: grafica_confusion(resultados, vectorizer, X_test, y_test)).pack(pady=3)
tk.Button(ventana, text="Distribucion del Dataset", command=lambda: grafica_distribucion()).pack(pady=3) 
ventana.mainloop()