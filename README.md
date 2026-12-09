# BAC · Explorador de bacteriemia

App educativa en Streamlit con un simulador, evaluación del modelo, análisis exploratorio y chat de Groq. El modelo se ejecuta en el navegador mediante [Stlite](https://github.com/whitphx/stlite). El sitio publica los árboles y estadísticas agregadas del estudio.

## Uso local

```bash
python -m pip install -r requirements.txt
python -m streamlit run docs/app.py
```

## GitHub Pages

En **Settings → Pages → Build and deployment → Source**, selecciona **GitHub Actions**. El flujo **Publicar BAC en GitHub Pages** se ejecuta con los cambios en `main` y también se puede iniciar desde **Actions**. La URL esperada para este repositorio es [manuelamr28.github.io/modeloBAC](https://manuelamr28.github.io/modeloBAC/).

## Asistente Groq

En la barra lateral, introduce la clave del proyecto y el identificador del modelo que usas en GroqCloud. La [API de Groq](https://console.groq.com/docs/api-reference) requiere el campo `model` en cada consulta. Si ejecutas Streamlit localmente puedes configurar `GROQ_API_KEY` y `GROQ_MODEL` como variables de entorno. En Pages cada usuario introduce su clave durante su sesión. Activa el envío del caso ficticio para obtener un comentario automático sobre el resultado y conversar sobre él con el asistente.

## Reproducir el modelo

Instala scikit-learn 1.7.2 y pandas 2.3, y desde la raíz ejecuta:

```bash
python -m pip install scikit-learn==1.7.2 pandas==2.3.3
PYTHONPATH=docs python train.py /ruta/Bacteremia_public_S2.csv
```

En PowerShell, configura primero `$env:PYTHONPATH = 'docs'` y luego ejecuta `python train.py RUTA_DEL_CSV`. El script reentrena el HistGradientBoosting con los hiperparámetros ganadores del notebook, calcula el umbral en predicciones fuera de pliegue y verifica la paridad de inferencia al exportar los árboles. La comparación de candidatos conserva el AUC de validación informado por el notebook.

El modelo exportado obtuvo AUC-ROC de 0,778, sensibilidad de 88,1 % y 28 falsos negativos en 2.939 registros de prueba, con un umbral de 0,276. La ejecución guardada en el notebook reportó AUC-ROC de 0,779, sensibilidad de 89,4 % y 25 falsos negativos, con un umbral de 0,279.

Datos de Viena atribuidos a sus autores bajo [CC BY 4.0](https://doi.org/10.5281/zenodo.7554815). Uso educativo. Los puntajes del modelo balanceado requieren calibración y validación clínica para interpretar riesgos individuales.
