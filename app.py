from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib
import os
from groq import Groq
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = Flask(__name__)
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

@app.route('/')
def inicio():
    return render_template('index.html', accuracy="--", resultado="--", explicacion="--",
                           dataset_val="fisheriris.csv", alg_entrenado="id3", mod_clasificador="id3",
                           a1="", a2="", a3="", a4="", test_size_val=30, estilo_ia_val="biologo")

@app.route('/entrenar', methods=['POST'])
def entrenar():
    dataset = request.form['dataset']
    algoritmo = request.form['algoritmo']
    porcentaje_test = float(request.form['test_size']) / 100.0
    
    df = pd.read_csv(dataset)
    X = df.drop(columns=["species"])
    y = df["species"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=porcentaje_test, random_state=42)
    
    if algoritmo == 'id3':
        modelo = DecisionTreeClassifier(criterion="entropy", random_state=42)
        archivo_guardado = "modelo_id3_iris.joblib"
    elif algoritmo == 'knn':
        modelo = KNeighborsClassifier(n_neighbors=3)
        archivo_guardado = "modelo_knn_iris.joblib"
        
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    accuracy = round(accuracy_score(y_test, y_pred) * 100, 2)
    
    joblib.dump(modelo, archivo_guardado)
    
    return render_template('index.html', accuracy=accuracy, resultado="--", explicacion="--",
                           dataset_val=dataset, alg_entrenado=algoritmo, mod_clasificador="id3",
                           a1="", a2="", a3="", a4="", test_size_val=int(porcentaje_test*100), estilo_ia_val="biologo")

@app.route('/clasificar', methods=['POST'])
def clasificar():
    modelo_seleccionado = request.form['modelo']
    estilo_ia = request.form['estilo_ia']
    
    atrib1 = request.form['atrib1']
    atrib2 = request.form['atrib2']
    atrib3 = request.form['atrib3']
    atrib4 = request.form['atrib4']
    
    if modelo_seleccionado == 'id3':
        modelo_cargado = joblib.load("modelo_id3_iris.joblib")
    elif modelo_seleccionado == 'knn':
        modelo_cargado = joblib.load("modelo_knn_iris.joblib")
        
    nuevo_ejemplo = np.array([[float(atrib1), float(atrib2), float(atrib3), float(atrib4)]])
    prediccion = modelo_cargado.predict(nuevo_ejemplo)[0]
    
    # Prompt Engineering: Jerarquía de conocimiento
    prompts = {
        "biologo": "Eres un biólogo experto y taxónomo botánico. Explica con un alto nivel de detalle científico y terminología académica (morfología, fenotipo) por qué estas medidas corresponden a esta especie de flor. Tu respuesta debe ser extensa, muy profesional y de al menos dos párrafos bien desarrollados.",
        "agricultor": "Eres un agricultor experimentado que cultiva a gran escala. Explica desde un enfoque práctico de campo, clima y rendimiento por qué estas medidas indican que es esta especie. Usa lenguaje de campo. Tu respuesta debe ser de longitud media (un párrafo de unas 60 a 80 palabras).",
        "jardinero": "Eres un jardinero apasionado y amable. Explica de forma muy sencilla, casera y estética por qué esta flor pertenece a esta especie según su tamaño, como si dieras un consejo de decoración de jardines. Tu respuesta debe ser muy corta y directa (máximo tres oraciones)."
    }
    
    system_prompt = prompts.get(estilo_ia, prompts["biologo"])
    mensaje_usuario = f"El modelo clasificó la flor como {prediccion} basándose en: largo de sépalo {atrib1}, ancho de sépalo {atrib2}, largo de pétalo {atrib3}, ancho de pétalo {atrib4}."
    
    try:
        chat_completion = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": mensaje_usuario}
            ],
            temperature=0.7,
            max_tokens=1024, # <-- Límite ampliado para respuestas largas
        )
        explicacion_ia = chat_completion.choices[0].message.content
    except Exception as e:
        explicacion_ia = "Error de conexión con la IA. Verifica tu API Key o tu conexión a internet."

    return render_template('index.html', accuracy="--", resultado=prediccion, explicacion=explicacion_ia,
                           dataset_val="fisheriris.csv", alg_entrenado="id3", mod_clasificador=modelo_seleccionado,
                           a1=atrib1, a2=atrib2, a3=atrib3, a4=atrib4, test_size_val=30, estilo_ia_val=estilo_ia)

if __name__ == '__main__':
    app.run(debug=True)