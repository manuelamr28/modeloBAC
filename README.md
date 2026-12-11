# BAC · Explorador de bacteriemia

App educativa en Streamlit con un simulador, evaluación del modelo, análisis exploratorio y chat de Groq. El modelo se ejecuta en el navegador mediante [Stlite](https://github.com/whitphx/stlite).

## Casos de prueba

Selecciona **Cargar caso aleatorio** para comparar una predicción con el hemocultivo observado. Puedes filtrar por verdadero positivo, verdadero negativo, falso positivo o falso negativo. Los registros se sortean sin repetición hasta agotar el grupo. Si cambias sus valores, la app trata el cálculo como una simulación. La base solo documenta el desenlace microbiológico.

## Umbral de decisión

La pestaña **Umbrales** abre con dos curvas calculadas sobre todos los puntajes distintos del conjunto de prueba. La línea continua y los puntos sólidos indican el umbral activo. La línea discontinua y los círculos abiertos indican el original. Pulsa **Probar 50 %** y luego **Restablecer 27,60 %** para comparar los resultados durante una presentación. Las pestañas **Casos**, **Evaluación**, **Datos** y **Asistente** dan acceso directo a las demás vistas.

El control ajusta la clasificación del último caso y de los 2.939 registros de prueba. Al cambiar el umbral se actualizan los filtros, la matriz de confusión, el punto de la curva ROC y el contexto del asistente. El puntaje del modelo y el hemocultivo observado permanecen iguales. **Restablecer 27,60 %** recupera el valor original sin redondear. Este ejercicio permite explorar el equilibrio entre omitir positivos y generar falsas alarmas. No establece indicaciones clínicas.

## Uso local

```bash
python -m pip install -r requirements.txt
python -m streamlit run docs/app.py
```

## GitHub Pages

En **Settings → Pages → Build and deployment → Source**, selecciona **GitHub Actions**. El flujo **Publicar BAC en GitHub Pages** se ejecuta con los cambios en `main` y también se puede iniciar desde **Actions**. La URL esperada para este repositorio es [manuelamr28.github.io/modeloBAC](https://manuelamr28.github.io/modeloBAC/).

## Asistente Groq

La pestaña **Consultar al asistente** está abierta a todos los visitantes. El servicio de Sites utiliza `openai/gpt-oss-120b` y conserva `GROQ_API_KEY` como secreto de servidor. El chat envía la pregunta y el historial reciente. Para añadir los datos y la predicción, activa **Explicar automáticamente cada resultado** o pide una explicación puntual en el simulador. Usa ejemplos públicos o ficticios. Las consultas consumen la cuota del proyecto de Groq y están sujetas a límites de frecuencia.

## Reproducir el modelo

Instala scikit-learn 1.7.2 y pandas 2.3, y desde la raíz ejecuta:

```bash
python -m pip install scikit-learn==1.7.2 pandas==2.3.3
PYTHONPATH=docs python train.py /ruta/Bacteremia_public_S2.csv
```

En PowerShell, configura primero `$env:PYTHONPATH = 'docs'` y luego ejecuta `python train.py RUTA_DEL_CSV`. El script reentrena el HistGradientBoosting con los hiperparámetros ganadores del notebook, calcula el umbral en predicciones fuera de pliegue y verifica la paridad de inferencia al exportar los árboles. La comparación de candidatos conserva el AUC de validación informado por el notebook.

El modelo exportado obtuvo AUC-ROC de 0,778, sensibilidad de 88,1 % y 28 falsos negativos en 2.939 registros de prueba, con un umbral de 0,276. La ejecución guardada en el notebook reportó AUC-ROC de 0,779, sensibilidad de 89,4 % y 25 falsos negativos, con un umbral de 0,279.

Datos de Georg Heinze, Medical University of Vienna, [Bacteremia](https://doi.org/10.5281/zenodo.7554815), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Se excluyeron ID y PAMY. El archivo de casos incluye las 50 entradas, la clase observada y la predicción de los 2.939 registros de prueba. Uso educativo. Los puntajes del modelo balanceado requieren calibración y validación clínica para interpretar riesgos individuales.
