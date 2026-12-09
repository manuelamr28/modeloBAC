import gzip
import json
import math
import os
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import altair as alt
import pandas as pd
import streamlit as st

from model import predict

st.set_page_config(page_title="BAC · Explorador de bacteriemia", page_icon="🧪", layout="wide")
st.markdown("""
<style>
.block-container { max-width: 1140px; padding-top: 3rem; }
.bac-hero { background: linear-gradient(115deg,#102d36,#155b5a); padding: 2rem;
  border-radius: 18px; color: #edf9f8; margin-bottom: 1.2rem; }
.bac-hero h1 { color: white; padding: .2rem 0; font-size: clamp(1.7rem, 4vw, 2.65rem); }
.bac-hero p { margin: .3rem 0; color:#d8efeb; }
[data-testid="stMetric"] { padding: .65rem .9rem; border: 1px solid #b9cfca;
  border-radius: 12px; }
</style>
<div class="bac-hero"><p>BAC · Explorador de modelos</p>
<h1>Predicción de bacteriemia</h1>
<p>Simula un caso, explora la evaluación del modelo y consulta al asistente.</p></div>
""", unsafe_allow_html=True)
st.caption("Demostración educativa con datos retrospectivos de Viena. Usa solo casos ficticios. "
           "El resultado no confirma ni descarta bacteriemia y no debe guiar decisiones clínicas.")


@st.cache_data
def load_report():
    with gzip.open(Path(__file__).with_name("bac.json.gz"), "rt", encoding="utf-8") as handle:
        return json.load(handle)


def pct(value, places=1):
    return f"{100 * value:.{places}f} %".replace(".", ",")


report = load_report()
fields = {field["name"]: field for field in report["fields"]}
threshold = report["threshold"]
tn, fp = report["cm"][0]
fn, tp = report["cm"][1]
labels = {
    "AGE": "Edad (años)", "SEX": "Sexo registrado", "SODIUM": "Sodio (mmol/L)",
    "CRP": "Proteína C reactiva (mg/dL)", "PLT": "Plaquetas (10⁹/L)",
    "NEUR": "Neutrófilos (%)", "WBC": "Leucocitos (10⁹/L)", "HGB": "Hemoglobina",
}


def example():
    row = {name: fields[name]["negative"] for name in report["importance"]}
    row.update(AGE=60, SEX=2)
    return row


def set_form(values):
    st.session_state.pop("result", None)
    st.session_state.pop("commentary", None)
    st.session_state.pop("messages", None)
    for name in fields:
        value = values.get(name)
        st.session_state[f"field_{name}"] = "" if value is None else f"{value:.8g}"
    st.session_state["sex"] = {1: "Masculino", 2: "Femenino"}.get(values.get("SEX"), "Sin dato")


def input_fields(names):
    columns = st.columns(3)
    for index, name in enumerate(names):
        with columns[index % len(columns)]:
            if name == "SEX":
                st.selectbox(labels[name], ["Sin dato", "Femenino", "Masculino"], key="sex")
                continue
            field = fields[name]
            st.text_input(
                labels.get(name, name), key=f"field_{name}", placeholder="Sin dato",
                help=f"{name} · Percentiles 1–99 en entrenamiento: "
                     f"{field['p01']:.4g} a {field['p99']:.4g}. "
                     "Escribe el valor en la escala del dataset.",
            )


def submitted_values():
    values = {}
    invalid = []
    for name in fields:
        if name == "SEX":
            value = {"Femenino": 2, "Masculino": 1}.get(st.session_state["sex"])
            if value is not None:
                values[name] = value
            continue
        text = st.session_state[f"field_{name}"].strip()
        if text:
            try:
                value = float(text.replace(",", "."))
                if not math.isfinite(value) or value < 0:
                    raise ValueError
                values[name] = value
            except ValueError:
                invalid.append(name)
    return values, invalid


def groq(messages, key, model):
    url = "https://api.groq.com/openai/v1/chat/completions"
    payload = dict(model=model, messages=messages, max_completion_tokens=1600)
    if model == "openai/gpt-oss-120b":
        payload["reasoning_effort"] = "low"
    body = json.dumps(payload)
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    if sys.platform == "emscripten":
        from js import XMLHttpRequest

        request = XMLHttpRequest.new()
        request.open("POST", url, False)
        for name, value in headers.items():
            request.setRequestHeader(name, value)
        request.send(body)
        status = request.status
        if status != 200:
            raise ValueError(groq_error(status))
        data = json.loads(request.responseText)
    else:
        headers["User-Agent"] = "ModeloBAC/1.0 (Streamlit)"
        try:
            with urlopen(Request(url, body.encode(), headers), timeout=25) as response:
                data = json.load(response)
        except HTTPError as error:
            if error.code == 403:
                details = error.read(8192).decode("utf-8", errors="replace")
                if "1010" in details or "cloudflare" in details.lower():
                    raise ValueError("El servicio de red de Groq rechazó la conexión.") from None
            raise ValueError(groq_error(error.code)) from None
    answer = data["choices"][0]["message"]["content"]
    if not answer:
        raise ValueError("El modelo devolvió una respuesta vacía. Intenta de nuevo.")
    return answer


def groq_error(status):
    return {
        400: "Groq rechazó la solicitud. Verifica el identificador del modelo.",
        401: "La clave de Groq no es válida.",
        403: "La clave no tiene acceso al modelo o proyecto solicitado.",
        404: "El modelo indicado no está disponible para esta clave.",
        429: "Groq alcanzó un límite de uso. Intenta más tarde.",
    }.get(status, f"Groq no pudo completar la consulta (HTTP {status}).")


def clear_assistant_context():
    st.session_state.pop("messages", None)
    st.session_state.pop("commentary", None)


def ask_groq(question, result=None, history=()):
    context = {
        "modelo": "HistGradientBoosting ajustado con pesos balanceados",
        "variables": list(fields), "total_variables": len(fields),
        "auc_prueba": report["auc"], "umbral": threshold,
        "sensibilidad_prueba": report["sensitivity"], "especificidad_prueba": report["specificity"],
        "falsos_negativos": fn, "vpn_prueba": report["npv"], "vpp_prueba": report["ppv"],
        "positivos_dataset": report["n_positive"], "registros_dataset": report["n"],
        "caso_simulado": result,
    }
    system = (
        "Eres el asistente educativo de la app BAC. Responde en español sobre la app y este modelo. "
        "Usa solo los hechos del contexto para cifras del modelo. El puntaje de clase positiva y "
        "su complemento suman 1, pero son salidas sin calibración clínica. La clase positiva se "
        "predice si el puntaje alcanza el umbral OOF, no según el mayor de los dos puntajes. "
        "Usa los recuentos exactos de total_variables, informadas y faltantes sin volver a contarlos. "
        "Si hay un caso, comenta la distancia al umbral, si los faltantes limitan su interpretación "
        "y el alcance de la clase. No atribuyas causas ni contribuciones individuales a variables. "
        "No hagas diagnóstico, no recomiendes tratamiento ni omitir cultivos. "
        "Las métricas de prueba describen grupos. Contexto: " + json.dumps(context, ensure_ascii=False)
    )
    messages = [{"role": "system", "content": system}, *history[-8:],
                {"role": "user", "content": question}]
    try:
        with st.spinner("Consultando a Groq…"):
            return groq(messages, api_key, model_id.strip())
    except ValueError as error:
        st.warning(str(error))
    except Exception:
        st.warning("No se pudo conectar con Groq. Revisa la conexión e inténtalo de nuevo.")
    return None


with st.sidebar:
    st.header("Asistente Groq")
    model_id = os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b"
    st.caption(f"Modelo · {model_id}")
    api_key = os.getenv("GROQ_API_KEY") or st.text_input(
        "Clave de API de Groq", type="password",
        help="La clave se usa en esta sesión para consultar a Groq.",
    ).strip()
    if not api_key:
        st.caption("Puedes simular casos y explorar las gráficas sin configurar el asistente.")
    share_case = st.checkbox(
        "Compartir el caso ficticio actual con Groq", key="share_case", on_change=clear_assistant_context
    )
    st.caption("Al activar esta opción, la consulta incluye los datos del formulario y la predicción.")

connected = bool(api_key and model_id.strip())
simulation, evaluation, exploration, chat = st.tabs(
    ["Simular caso", "Evaluar modelo", "Explorar datos", "Consultar al asistente"]
)

with simulation:
    st.header("Simular un caso")
    st.write("Completa los datos disponibles. Puedes escribir decimales con coma o punto.")
    demo, clear = st.columns(2)
    demo.button("Cargar ejemplo sintético", on_click=set_form, args=(example(),))
    clear.button("Limpiar caso", on_click=set_form, args=({},))
    primary = ["AGE", "SEX", *[name for name in list(report["importance"])[:10] if name not in {"AGE", "SEX"}]]
    with st.form("simulation"):
        input_fields(primary)
        with st.expander("Más variables de laboratorio"):
            input_fields([name for name in fields if name not in primary])
        submitted = st.form_submit_button("Calcular predicción", type="primary")
    if submitted:
        values, invalid = submitted_values()
        for key in ("result", "commentary", "messages"):
            st.session_state.pop(key, None)
        if invalid:
            st.error("Revisa los valores numéricos de " + ", ".join(invalid) + ".")
        elif not values:
            st.error("Completa al menos un campo para simular el caso.")
        else:
            score = predict(report, values)
            st.session_state.result = dict(
                entradas=values, informadas=len(values), faltantes=len(fields) - len(values),
                puntaje_positivo=score,
                puntaje_negativo=1 - score, clase=int(score >= threshold),
                distancia_al_umbral=score - threshold,
            )
    result = st.session_state.get("result")
    if result:
        score = result["puntaje_positivo"]
        positive = result["clase"]
        st.subheader("Clase predicha · " + ("Bacteriemia" if positive else "No bacteriemia"))
        a, b, c = st.columns(3)
        a.metric("Puntaje de bacteriemia", pct(score, 2))
        b.metric("Puntaje de no bacteriemia", pct(1 - score, 2))
        c.metric("Umbral de clase positiva", pct(threshold, 2))
        st.progress(score, text="Puntaje de clase positiva")
        delta = score - threshold
        relation = "por encima" if delta > 0 else "por debajo"
        distance = f"{100 * abs(delta):.2f}".replace(".", ",")
        distance_text = f"{distance} puntos porcentuales {relation} del umbral" if delta else "igual al umbral"
        st.write(f"El puntaje está {distance_text}. Se informaron "
                 f"{len(result['entradas'])} de {len(fields)} variables.")
        st.caption("Los puntajes provienen de un modelo con pesos de clase balanceados y carecen de "
                   "calibración como probabilidades individuales. En prueba hubo "
                   f"{fn} falsos negativos y {fp} falsos positivos.")
        if connected and share_case and (submitted or st.button("Comentar este resultado con Groq")):
            answer = ask_groq("Explica en pocas frases cómo interpretar el resultado de este caso ficticio.", result)
            if answer:
                st.session_state.commentary = answer
        if share_case and st.session_state.get("commentary"):
            st.markdown("#### Comentario del asistente")
            st.markdown(st.session_state.commentary)
        with st.expander("Datos que usó esta predicción"):
            st.dataframe(list({"Variable": name, "Valor": value} for name, value in result["entradas"].items()),
                         hide_index=True, use_container_width=True)

with evaluation:
    st.header("Desempeño en prueba")
    st.caption(f"Conjunto reservado de {report['n_test']:,} registros. Umbral elegido con predicciones "
               f"fuera de pliegue en entrenamiento para alcanzar {pct(report['cv_sensitivity'])} de sensibilidad.")
    for column, (name, value) in zip(st.columns(5), (
        ("AUC-ROC", f"{report['auc']:.3f}".replace(".", ",")),
        ("Sensibilidad", pct(report["sensitivity"])), ("Especificidad", pct(report["specificity"])),
        ("Valor predictivo negativo", pct(report["npv"])), ("Valor predictivo positivo", pct(report["ppv"])),
    )):
        column.metric(name, value)
    left, right = st.columns(2)
    with left:
        st.subheader("Curva ROC")
        roc = pd.DataFrame(report["roc"], columns=["Falsos positivos", "Sensibilidad"])
        diagonal = pd.DataFrame({"Falsos positivos": [0, 1], "Sensibilidad": [0, 1]})
        encoding = dict(x=alt.X("Falsos positivos:Q", axis=alt.Axis(format="%")),
                        y=alt.Y("Sensibilidad:Q", axis=alt.Axis(format="%")))
        chart = alt.Chart(roc).mark_line(color="#0a766e", strokeWidth=3).encode(
            **encoding, tooltip=["Falsos positivos", "Sensibilidad"]
        ) + alt.Chart(diagonal).mark_line(color="#879c9a", strokeDash=[5, 5]).encode(**encoding)
        st.altair_chart(chart, use_container_width=True)
    with right:
        st.subheader("Matriz de confusión")
        matrix = pd.DataFrame([
            dict(Real=real, Predicción=pred, Registros=count, Fracción=count / sum(row),
                 Texto=f"{count} · {pct(count / sum(row))}")
            for real, row in zip(["Negativa", "Positiva"], report["cm"])
            for pred, count in zip(["Negativa", "Positiva"], row)
        ])
        base = alt.Chart(matrix).encode(x="Predicción:N", y="Real:N")
        heatmap = base.mark_rect().encode(
            color=alt.Color("Fracción:Q", scale=alt.Scale(domain=[0, 1], scheme="tealblues"),
                            legend=None),
            tooltip=["Real", "Predicción", "Registros", alt.Tooltip("Fracción:Q", format=".1%")],
        )
        annotations = base.mark_text(fontSize=14).encode(
            text="Texto:N", color=alt.condition("datum.Fracción > 0.58", alt.value("white"), alt.value("#102d36"))
        )
        st.altair_chart((heatmap + annotations).properties(height=225), use_container_width=True)
    st.write(f"El {pct(report['low_fraction'])} quedó por debajo del umbral. "
             f"Entre esos registros hubo {fn} hemocultivos positivos.")
    st.subheader("Comparación en validación cruzada")
    st.caption("Resultados guardados en el notebook. Cinco pliegues estratificados en entrenamiento.")
    st.dataframe(pd.DataFrame(report["comparison"], columns=["Modelo", "AUC media", "Desv. estándar"]),
                 hide_index=True, use_container_width=True)
    with st.expander("Hiperparámetros y preparación"):
        st.write("División estratificada 80/20 con semilla 42. Se excluyeron ID y PAMY. "
                 "Las variables faltantes se conservan y los árboles aprenden cómo encaminarlas.")
        st.write(f"El ajuste utilizó {report['iterations']} iteraciones con parada temprana.")
        st.json(report["parameters"])

with exploration:
    st.header("Datos y variables")
    a, b, c = st.columns(3)
    a.metric("Registros", f"{report['n']:,}".replace(",", "."))
    b.metric("Hemocultivos positivos", pct(report["n_positive"] / report["n"]))
    c.metric("Variables de entrada", len(fields))
    st.caption(f"Entrenamiento {report['n_train']:,} · Prueba {report['n_test']:,}".replace(",", "."))
    st.subheader("Importancia por permutación")
    st.caption("Caída media del AUC en prueba al permutar cada variable diez veces. "
               "Describe el comportamiento agregado del modelo.")
    ranking = pd.DataFrame(list(report["importance"].items()), columns=["Variable", "Caída del AUC"])
    st.altair_chart(alt.Chart(ranking).mark_bar(color="#147c74", cornerRadiusEnd=4).encode(
        x="Caída del AUC:Q", y=alt.Y("Variable:N", sort="-x"),
        tooltip=["Variable", alt.Tooltip("Caída del AUC:Q", format=".4f")],
    ).properties(height=355), use_container_width=True)
    st.subheader("Medianas por clase en entrenamiento")
    st.dataframe([
        {"Variable": name, "Hemocultivo negativo": fields[name]["negative"],
         "Hemocultivo positivo": fields[name]["positive"]}
        for name in list(report["importance"])[:10]
    ], hide_index=True, use_container_width=True)
    with st.expander("Cobertura de variables y escala de entrada"):
        st.dataframe([
            {"Variable": name, "% sin dato": round(field["missing"] * 100, 1),
             "Percentil 1": field["p01"], "Percentil 99": field["p99"]}
            for name, field in sorted(fields.items(), key=lambda item: -item[1]["missing"])
        ], hide_index=True, use_container_width=True)
    st.markdown("Fuente de datos · [Conjunto público de Viena, CC BY 4.0](https://doi.org/10.5281/zenodo.7554815).")

with chat:
    st.header("Consulta sobre BAC")
    st.write("Pregunta por el formulario, el umbral, las métricas o la interpretación de tu simulación.")
    if not connected:
        st.info("Para conversar, introduce tu clave de Groq en la barra lateral. El modelo ya está seleccionado.")
    if st.button("Limpiar conversación"):
        st.session_state.pop("messages", None)
    history = st.session_state.setdefault("messages", [])
    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input("Escribe una pregunta", disabled=not connected, max_chars=2000)
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            answer = ask_groq(question, st.session_state.get("result") if share_case else None, history)
            if answer:
                st.markdown(answer)
                history.extend([{"role": "user", "content": question},
                                {"role": "assistant", "content": answer}])
