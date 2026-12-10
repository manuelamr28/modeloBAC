import gzip
import json
import math
import random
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
st.caption("Demostración educativa con datos retrospectivos de Viena. Usa casos públicos o ficticios. "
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
    st.session_state.pop("original", None)
    st.session_state.pop("just_loaded", None)
    st.session_state.pop("result", None)
    st.session_state.pop("commentary", None)
    st.session_state.pop("messages", None)
    for name in fields:
        value = values.get(name)
        st.session_state[f"field_{name}"] = "" if value is None else str(value)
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


@st.cache_resource
def load_cases():
    with gzip.open(Path(__file__).with_name("cases.json.gz"), "rt", encoding="utf-8") as data:
        return json.load(data)


outcomes = {
    (1, 1): ("Verdadero positivo", "El modelo identificó la bacteriemia registrada.", tp),
    (0, 0): ("Verdadero negativo", "El modelo anticipó correctamente el hemocultivo negativo.", tn),
    (0, 1): ("Falso positivo", "El modelo señaló bacteriemia y el hemocultivo fue negativo.", fp),
    (1, 0): ("Falso negativo", "El modelo pasó por alto una bacteriemia registrada.", fn),
}
filters = {"Todos los casos": None, **{item[0]: key for key, item in outcomes.items()}}


def compute_result(values, original=None):
    score = predict(report, values)
    result = dict(
        entradas=values, informadas=len(values), faltantes=len(fields) - len(values),
        puntaje_positivo=score, puntaje_negativo=1 - score,
        clase=int(score >= threshold), distancia_al_umbral=score - threshold,
    )
    if original and values == original["values"]:
        actual = original["actual"]
        result.update(hemocultivo="positivo" if actual else "negativo",
                      resultado=outcomes[actual, result["clase"]][0],
                      acierto=bool(actual == result["clase"]))
    return result


def random_case():
    cases = load_cases()
    group = filters[st.session_state.group]
    candidates = [i for i, (actual, predicted, _) in enumerate(cases)
                  if group is None or group == (actual, predicted)]
    recent = st.session_state.setdefault("recent", set())
    available = [i for i in candidates if i not in recent]
    if not available:
        recent.difference_update(candidates)
        available = candidates
    index = random.choice(available)
    recent.add(index)
    actual, _, row = cases[index]
    values = {name: value for name, value in zip(fields, row) if value is not None}
    set_form(values)
    original = dict(number=index + 1, actual=actual, values=values)
    st.session_state.original = original
    st.session_state.result = compute_result(values, original)
    st.session_state.just_loaded = True


def show_reference(result):
    original = st.session_state.get("original")
    if "hemocultivo" not in result:
        if original:
            st.info("Modificaste los valores del caso. El resultado observado corresponde al registro "
                    "original. Para esta simulación se desconoce el desenlace.")
        else:
            st.info("Simulación sin hemocultivo de referencia. Carga un caso de prueba para comprobar el acierto.")
        return
    actual = original["actual"]
    predicted = result["clase"]
    kind, explanation, count = outcomes[actual, predicted]
    with st.container(border=True):
        st.subheader(f"Caso de prueba {original['number']:04d} · {kind}")
        real, estimate, verdict = st.columns(3)
        real.metric("Hemocultivo observado", "Positivo" if actual else "Negativo")
        estimate.metric("Predicción del modelo", "Positiva" if predicted else "Negativa")
        verdict.metric("¿Acertó el modelo?", "Sí" if actual == predicted else "No")
        st.write("**Bacteriemia documentada.** " + (
            "Sí. El registro corresponde a un hemocultivo positivo." if actual else
            "No se documentó bacteriemia en el hemocultivo de este registro. "
            "Un resultado negativo por sí solo no excluye una infección."
        ))
        st.write(f"**Evaluación del caso.** {explanation} El puntaje positivo fue "
                 f"{pct(result['puntaje_positivo'], 2)} y el umbral de decisión fue {pct(threshold, 2)}.")
        denominator = (tp + fn) if actual else (tn + fp)
        group_name = "positivos" if actual else "negativos"
        st.write(f"**En el conjunto de prueba.** De los {denominator} hemocultivos {group_name}, "
                 f"{count} tuvieron esta misma clasificación ({pct(count / denominator)}).")
        st.caption("El desenlace registrado es el resultado del hemocultivo. La base no informa "
                   "el tratamiento, la recuperación, el alta ni la mortalidad. El número de caso "
                   "indica su posición en la muestra de prueba.")


CHAT_URL = "https://modelo-bac-groq-mr28.foldedchar4.chatgpt.site/chat"


def query_service(question, result, history):
    turns = [{"role": m["role"], "content": m["content"][:1800]} for m in history[-6:]]
    body = json.dumps({"question": question, "case": result, "history": turns}, ensure_ascii=False)
    if sys.platform == "emscripten":
        from js import XMLHttpRequest

        req = XMLHttpRequest.new()
        req.open("POST", CHAT_URL, False)
        req.setRequestHeader("Content-Type", "text/plain;charset=UTF-8")
        req.send(body)
        status, content = req.status, req.responseText
    else:
        headers = {"Content-Type": "text/plain;charset=UTF-8",
                   "User-Agent": "ModeloBAC/1.0", "Origin": "https://manuelamr28.github.io"}
        try:
            with urlopen(Request(CHAT_URL, body.encode(), headers), timeout=30) as response:
                status, content = response.status, response.read()
        except HTTPError as error:
            status, content = error.code, None
    if status == 429:
        st.warning("El asistente alcanzó su límite temporal de consultas. Inténtalo en un minuto.")
        return None
    if status != 200:
        raise ConnectionError
    return json.loads(content)["answer"]


def clear_assistant_context():
    st.session_state.pop("messages", None)
    st.session_state.pop("commentary", None)


def ask_groq(question, result=None, history=()):
    try:
        with st.spinner("Consultando al asistente…"):
            return query_service(question, result, history)
    except Exception:
        st.warning("El asistente no pudo responder. Inténtalo de nuevo en unos instantes.")
        return None


with st.sidebar:
    st.header("Asistente de BAC")
    st.caption("Groq · GPT-OSS 120B")
    share_case = st.checkbox(
        "Explicar automáticamente cada resultado", key="share_case", on_change=clear_assistant_context
    )
    st.caption("Al activarlo, se envían a Groq los valores del caso, la predicción y el hemocultivo "
               "si está disponible. Usa únicamente los ejemplos públicos o datos ficticios.")

simulation, evaluation, exploration, chat = st.tabs(
    ["Simular caso", "Evaluar modelo", "Explorar datos", "Consultar al asistente"]
)

with simulation:
    st.header("Casos de prueba")
    st.write("Carga un registro al azar para comparar la predicción con su hemocultivo. "
             "Los 2.939 casos se reservaron para la evaluación del modelo.")
    choose, draw = st.columns([1, 1], vertical_alignment="bottom")
    choose.selectbox("Tipo de resultado", list(filters), key="group")
    draw.button("Cargar caso aleatorio", type="primary", on_click=random_case, use_container_width=True)
    if filters[st.session_state.group] is not None:
        st.caption("El filtro selecciona casos de una sola categoría. Su frecuencia difiere de la muestra completa.")
    demo, clear = st.columns(2)
    demo.button("Cargar ejemplo sintético", on_click=set_form, args=(example(),), use_container_width=True)
    clear.button("Limpiar caso", on_click=set_form, args=({},), use_container_width=True)
    comparison = st.empty()
    st.subheader("Datos del caso")
    st.caption("Completa o edita el formulario y pulsa Calcular predicción. Se aceptan comas y puntos decimales.")
    primary = ["AGE", "SEX", *[name for name in list(report["importance"])[:10] if name not in {"AGE", "SEX"}]]
    with st.form("simulation"):
        input_fields(primary)
        with st.expander("Más variables de laboratorio"):
            input_fields([name for name in fields if name not in primary])
        submitted = st.form_submit_button("Calcular predicción", type="primary")
    if submitted:
        values, invalid = submitted_values()
        clear_assistant_context()
        st.session_state.pop("result", None)
        if invalid:
            st.error("Revisa los valores numéricos de " + ", ".join(invalid) + ".")
        elif not values:
            st.error("Completa al menos un campo para simular el caso.")
        else:
            st.session_state.result = compute_result(values, st.session_state.get("original"))
    result = st.session_state.get("result")
    just_loaded = st.session_state.pop("just_loaded", False)
    if result:
        score = result["puntaje_positivo"]
        positive = result["clase"]
        with comparison.container():
            show_reference(result)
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
        if not share_case:
            st.caption("Al pedir una explicación se envían a Groq los datos del caso y el resultado.")
        if (share_case and (submitted or just_loaded)) or st.button("Explicar este resultado con Groq"):
            answer = ask_groq("Explica el resultado, el umbral y el acierto si hay hemocultivo observado.", result)
            if answer:
                st.session_state.commentary = answer
        if st.session_state.get("commentary"):
            st.markdown("#### Comentario del asistente")
            st.markdown(st.session_state.commentary)
        with st.expander("Datos que usó esta predicción"):
            st.dataframe([{"Variable": name, "Valor": value} for name, value in result["entradas"].items()],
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
    st.markdown("Fuente · Georg Heinze, [Bacteremia](https://doi.org/10.5281/zenodo.7554815), Universidad Médica de Viena. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Muestra de prueba sin ID ni PAMY.")

with chat:
    st.header("Consulta sobre BAC")
    st.write("Pregunta por el formulario, el umbral, las métricas o la interpretación de tu simulación.")
    if share_case and st.session_state.get("result"):
        st.caption("El asistente tiene el contexto del último cálculo.")
    else:
        st.caption("Para consultar el último cálculo, activa la explicación automática en la barra lateral.")
    if st.button("Limpiar conversación"):
        st.session_state.pop("messages", None)
    history = st.session_state.setdefault("messages", [])
    for message in history:
        with st.chat_message(message["role"]):
            st.text(message["content"])
    question = st.chat_input("Escribe una pregunta", max_chars=2000)
    if question:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            answer = ask_groq(question, st.session_state.get("result") if share_case else None, history)
            if answer:
                st.markdown(answer)
                history.extend([{"role": "user", "content": question},
                                {"role": "assistant", "content": answer}])
