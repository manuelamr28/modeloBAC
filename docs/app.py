import gzip
import json
import math
import random
import sys
from bisect import bisect_left
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import altair as alt
import pandas as pd
import streamlit as st

from model import predict

st.set_page_config(page_title="BAC · Explorador de bacteriemia", page_icon="🧪", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("""
<style>
.block-container { max-width: 1160px; padding-top: 3.7rem; }
.bac-hero { background: radial-gradient(ellipse at 92% 48%,#117375 0%,transparent 55%),
  linear-gradient(105deg,#092536,#103c4b); padding: 1.8rem 2rem; position: relative;
  border-radius: 22px; overflow: hidden; color: #edf9f8; margin-bottom: .7rem; }
.bac-copy { width: 65%; position:relative; z-index:1; }
.bac-hero .title { color: white; padding: .4rem 0; font-weight:750; line-height:1.12; font-size: clamp(1.7rem, 3.3vw, 2.5rem); }
.bac-hero p { margin: .25rem 0; color:#d8efeb; line-height:1.45; }
.bac-hero .brand { font-weight:650; letter-spacing:.12em; font-size:.78rem; color:#9be7dc; }
.blood { position:absolute; width:35%; height:100%; right:0; top:0; pointer-events:none;
  background:radial-gradient(circle at 70% 66%,#afffee55 2px,transparent 3px) 0 0/83px 57px,
  radial-gradient(circle at 40% 30%,#e6fffd35 1px,transparent 2px) 0 0/53px 39px; }
.blood i { position:absolute; display:block; left:var(--x); top:var(--y);
  transform:rotate(var(--a)); animation:float-cell 8s ease-in-out infinite alternate;
  animation-delay:var(--delay); }
.blood .disc { width:var(--w); aspect-ratio:1.28; border-radius:50%;
  background:radial-gradient(ellipse at 51% 53%,#af2547 5%,#d64655 31%,#ff8f7f 53%,#fc706a 65%,#d93655 78%);
  box-shadow:inset 1px 3px 4px #ffb8a577,inset -3px -6px 6px #89173555,0 10px 18px #031c3240; }
.blood .rod { width:var(--w); height:19px; border-radius:24px;
  background:radial-gradient(circle,#13756899 1.5px,transparent 2px) 0 0/11px 9px,
  linear-gradient(#ccf9c3,#67d6ad); border:2px solid #b2f4cd;
  box-shadow:0 0 0 4px #7effcb21,0 6px 12px #0d214742; }
.blood .rod:after { content:""; position:absolute; width:22px; height:12px;
  left:95%; top:6px; border:2px solid #98e0c3; border-left:0; border-bottom:0;
  border-radius:0 100% 0 0; transform:rotate(-12deg); }
.blood i:nth-child(1) {--x:8%;--y:10%;--w:52px;--a:32deg;--delay:-6s}
.blood i:nth-child(2) {--x:39%;--y:24%;--w:80px;--a:-27deg;--delay:-4s}
.blood i:nth-child(3) {--x:73%;--y:65%;--w:66px;--a:44deg;--delay:-1s}
.blood i:nth-child(4) {--x:12%;--y:82%;--w:76px;--a:25deg;--delay:-3s}
.blood i:nth-child(5) {--x:10%;--y:54%;--w:52px;--a:-38deg;--delay:-2s}
.blood i:nth-child(6) {--x:71%;--y:13%;--w:47px;--a:27deg;--delay:-7s}
.blood i:nth-child(7) {--x:47%;--y:74%;--w:38px;--a:12deg;--delay:-5s}
@keyframes float-cell {
  from { transform:translate(-7px,-7px) rotate(var(--a)); }
  to { transform:translate(9px,9px) rotate(calc(var(--a) + 14deg)); }
}
@media (prefers-reduced-motion: reduce) { .blood i {animation:none} }
@media (max-width: 640px) {
  .bac-hero {padding:1.2rem 1.1rem 6.2rem} .bac-copy {width:100%}
  .blood {width:100%; top:auto; bottom:-4px; height:92px; transform:scale(.85);}
}
.bac-ruler { height:10px; margin:18px 7px 12px; position:relative; border-radius:8px;
  background:linear-gradient(to right,#b6d7d5 var(--cut),#08766e var(--cut)); }
.bac-ruler:before {content:"";position:absolute;top:-7px;height:24px;left:var(--cut);
  border-left:3px solid #16394a;}
.bac-ruler:after {content:"";position:absolute;left:var(--score);top:50%;width:18px;height:18px;
  background:#e76a53;border-radius:50%;border:3px solid white;box-shadow:0 0 0 1px #a04130;
  transform:translate(-50%,-50%);}
[data-testid="stMetric"] { padding: .65rem .9rem; border: 1px solid #b9cfca;
  border-radius: 12px; }
[data-baseweb="tab-list"] {gap:.3rem; padding:.25rem; background:#e6f2ef; border-radius:12px;}
[data-baseweb="tab"] {padding:0 .9rem; min-height:44px;}
[data-baseweb="tab"][aria-selected="true"] {background:white; border-radius:9px; font-weight:700;}
@media (max-width:640px) {
  [data-baseweb="tab-list"] {gap:0; flex-wrap:wrap; height:auto;}
  [data-baseweb="tab"] {padding:0 .55rem; min-height:40px;}
  [data-baseweb="tab-highlight"] {display:none;}
}
</style>
<div class="bac-hero"><div class="bac-copy"><p class="brand">BAC · LABORATORIO INTERACTIVO</p>
<div class="title" role="heading" aria-level="1">Predicción de bacteriemia</div>
<p>Explora un caso y ajusta el umbral para ver qué cambia en la predicción.</p></div>
<div class="blood" aria-hidden="true">
<i class="disc"></i><i class="disc"></i><i class="disc"></i><i class="disc"></i>
<i class="rod"></i><i class="rod"></i><i class="rod"></i>
</div></div>
""", unsafe_allow_html=True)
st.caption("Demostración educativa con datos retrospectivos de Viena. Usa casos públicos o ficticios. "
           "El resultado no confirma ni descarta bacteriemia y no debe guiar decisiones clínicas.")


@st.cache_data
def load_report():
    with gzip.open(Path(__file__).with_name("bac.json.gz"), "rt", encoding="utf-8") as handle:
        return json.load(handle)


def pct(value, places=1):
    if value is None:
        return "Sin datos"
    return f"{100 * value:.{places}f} %".replace(".", ",")


report = load_report()
fields = {field["name"]: field for field in report["fields"]}
reference = report["threshold"]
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


def reset_threshold():
    st.session_state.cutoff = round(100 * reference, 2)

def demo_threshold():
    st.session_state.cutoff = 50.0


@st.cache_resource
def threshold_series():
    scores = report["test_scores"]
    pos, neg = [], []
    for (actual, _, _), score in zip(load_cases(), scores, strict=True):
        (pos if actual else neg).append(score)
    pos.sort()
    neg.sort()
    return pd.DataFrame([
        (cut, (len(pos) - bisect_left(pos, cut)) / len(pos), bisect_left(neg, cut) / len(neg))
        for cut in sorted({0.0, *scores, 1.0})
    ], columns=["Umbral", "Sensibilidad", "Especificidad"])


def draw_thresholds(cut, sens, spec):
    x = alt.X("Umbral:Q", title="Umbral de decisión", scale=alt.Scale(domain=[0, 1], nice=False),
              axis=alt.Axis(format=".0%", tickCount=6))
    y = alt.Y("Tasa:Q", title=None, scale=alt.Scale(domain=[0, 1], nice=False),
              axis=alt.Axis(format=".0%", tickCount=6))
    palette = alt.Scale(domain=["Sensibilidad", "Especificidad"], range=["#08766e", "#a44e21"])
    curves = alt.Chart(threshold_series()).transform_fold(
        ["Sensibilidad", "Especificidad"], as_=["Métrica", "Tasa"]
    ).mark_line(interpolate="step-before", strokeWidth=2.6, clip=True).encode(
        x=x, y=y, color=alt.Color("Métrica:N", scale=palette, legend=alt.Legend(title=None, orient="top")))
    def mark(name, value, rates, original):
        data = pd.DataFrame([dict(Marca=name, Umbral=value, Métrica=k, Tasa=v)
                             for k,v in zip(("Sensibilidad","Especificidad"), rates)])
        rule = alt.Chart(data.iloc[:1]).mark_rule(
            color="#685579" if original else "#143641", strokeWidth=4 if original else 1.5,
            strokeDash=[5,4] if original else [1,0]).encode(x=x)
        dots = alt.Chart(data).mark_point(filled=True, size=180 if original else 58, opacity=1,
            fill="white" if original else "#143641", stroke="#685579" if original else "white",
            strokeWidth=2 if original else 1).encode(x=x, y=y, tooltip=[
                "Marca:N", alt.Tooltip("Umbral:Q",format=".2%"), "Métrica:N", alt.Tooltip("Tasa:Q",format=".1%")])
        return rule, dots
    r0, p0 = mark("Original",reference,(report["sensitivity"], report["specificity"]),True)
    r1, p1 = mark("Activo",cut,(sens,spec),False)
    chart = (r0 + r1 + curves + p0 + p1).properties(height=220)
    st.altair_chart(chart, use_container_width=True)


def classify_cases(cut):
    matrix = [[0, 0], [0, 0]]
    grouped = {(a, b): [] for a in (0, 1) for b in (0, 1)}
    for index, (case, score) in enumerate(zip(load_cases(), report["test_scores"], strict=True)):
        actual = case[0]
        predicted = int(score >= cut)
        matrix[actual][predicted] += 1
        grouped[actual, predicted].append(index)
    return matrix, grouped


comparison_tab, simulation, evaluation, exploration, chat = st.tabs(
    ["Umbrales", "Casos", "Evaluación", "Datos", "Asistente"]
)
if "cutoff" not in st.session_state:
    reset_threshold()
with comparison_tab:
    st.subheader("Sensibilidad y especificidad según el umbral")
    st.caption("Mueve el umbral o pulsa Probar 50 % para compararlo con el original. "
               "En Casos puedes cargar un hemocultivo y volver aquí para ver cómo cambia su clasificación.")
    adjust, demo_cut, restore = st.columns([3, 1, 1.4], vertical_alignment="center")
    selected = adjust.slider("Umbral de decisión (%)", 0.0, 100.0, step=0.01,
                             format="%.2f %%", key="cutoff")
    restore.button("Restablecer 27,60 %", on_click=reset_threshold, use_container_width=True)
    demo_cut.button("Probar 50 %", on_click=demo_threshold, use_container_width=True)
    threshold = reference if selected == round(100 * reference, 2) else selected / 100
    cm, grouped = classify_cases(threshold)
    (tn, fp), (fn, tp) = cm
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    npv = tn / (tn + fn) if tn + fn else None
    ppv = tp / (tp + fp) if tp + fp else None
    draw_thresholds(threshold, sensitivity, specificity)
    st.caption(f"Línea continua y puntos sólidos · Activo {pct(threshold,2)}. "
               f"Línea discontinua y círculos abiertos · Original {pct(reference,2)}. "
               + ("Las marcas coinciden." if threshold == reference else
                  "Cada punto indica la sensibilidad o la especificidad en ese umbral."))
    st.caption(f"Referencia original · Sensibilidad {pct(report['sensitivity'])} · "
               f"Especificidad {pct(report['specificity'])}. Las cifras de abajo corresponden al umbral activo.")
    stats = st.columns(4)
    stats[0].metric("Sensibilidad", pct(sensitivity))
    stats[1].metric("Especificidad", pct(specificity))
    stats[2].metric("Falsos negativos", str(fn))
    stats[3].metric("Falsos positivos", str(fp))
    current_case = st.empty()
    st.write(f"Con este umbral, el modelo detecta **{tp} de {tp + fn}** hemocultivos positivos "
             f"y deja pasar **{fn}**. También genera **{fp}** falsas alarmas entre los {tn + fp} negativos.")
    with st.expander("¿Por qué puede convenir una sensibilidad más alta?"):
        st.write("Un **falso negativo** ocurre cuando el hemocultivo es positivo y el modelo lo "
                 "clasifica como negativo. Si se busca que pasen inadvertidos menos casos, bajar el "
                 "umbral puede aumentar la sensibilidad. A cambio, se pueden generar más **falsos "
                 "positivos**, es decir, alertas en registros con hemocultivo negativo.")
        st.write("En esta muestra, al bajar el umbral del 50 % al 27,60 %, los falsos negativos "
                 "bajan de 94 a 28 y los falsos positivos suben de 603 a 1.396. Esto supone detectar "
                 "66 positivos adicionales y generar 793 falsas alarmas más.")
        st.write("Una alerta podría motivar una revisión clínica. El modelo no identifica el origen "
                 "de la infección ni evalúa el estado de un catéter o su apósito. Una limpieza "
                 "adicional o un cambio de apósito requieren valoración del sitio y el protocolo "
                 "asistencial correspondiente. El puntaje por sí solo no justifica esas intervenciones.")
        st.markdown("[Recomendaciones de los CDC sobre el cuidado de catéteres y apósitos]"
                    "(https://www.cdc.gov/infection-control/hcp/intravascular-catheter-related-infections/summary-recommendations.html)")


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
        clase=int(score >= threshold), umbral=threshold, distancia_al_umbral=score - threshold,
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
    candidates = range(len(cases)) if group is None else grouped[group]
    if not candidates:
        return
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
    evaluation_data = dict(umbral=threshold, sensibilidad=sensitivity, especificidad=specificity,
                           vpp=ppv, vpn=npv, verdaderos_positivos=tp, verdaderos_negativos=tn,
                           falsos_positivos=fp, falsos_negativos=fn)
    body = json.dumps({"question": question, "case": result, "history": turns,
                       "evaluation": evaluation_data}, ensure_ascii=False)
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


with chat:
    st.header("Consulta sobre BAC")
    st.write("Pregunta por el formulario, el umbral, las métricas o la interpretación de tu simulación.")
    st.caption("Groq · GPT-OSS 120B")
    share_case = st.checkbox(
        "Explicar automáticamente cada resultado", key="share_case", on_change=clear_assistant_context
    )
    st.caption("Al activarlo, se envían a Groq los valores del caso, la predicción y el hemocultivo "
               "si está disponible. Usa únicamente los ejemplos públicos o datos ficticios.")

threshold_changed = st.session_state.get("last_cut", threshold) != threshold
st.session_state.last_cut = threshold
if threshold_changed:
    clear_assistant_context()
    if "result" in st.session_state:
        st.session_state.result = compute_result(st.session_state.result["entradas"],
                                                 st.session_state.get("original"))

with simulation:
    st.header("Casos de prueba")
    st.caption(f"Umbral activo · {pct(threshold,2)}. Puedes cambiarlo en Umbrales y conservar este caso.")
    st.write("Carga un registro al azar para comparar la predicción con su hemocultivo. "
             "Los 2.939 casos se reservaron para la evaluación del modelo.")
    choose, draw = st.columns([1, 1], vertical_alignment="bottom")
    choose.selectbox("Tipo de resultado", list(filters), key="group")
    selected_group = filters[st.session_state.group]
    empty_group = selected_group is not None and not grouped[selected_group]
    draw.button("Cargar caso aleatorio", type="primary", on_click=random_case,
                use_container_width=True, disabled=empty_group)
    if empty_group:
        st.info("No hay casos de esta categoría con el umbral actual. Cambia el filtro o ajusta el umbral.")
    elif selected_group is not None:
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
        new_class = "Positiva" if positive else "Negativa"
        original_class = "positiva" if score >= reference else "negativa"
        outcome = result.get("resultado", "Simulación")
        with current_case.container():
            st.markdown(f'<style>.bac-ruler{{--cut:{100 * threshold}%;--score:{100 * score}%}}</style>'
                        '<div class="bac-ruler" aria-hidden="true"></div>', unsafe_allow_html=True)
            st.markdown(f"**Caso actual · {new_class} · {outcome}**")
            st.caption(f"Punto coral · Puntaje {pct(score, 2)}　│　Línea · Umbral {pct(threshold, 2)}　│　"
                       f"Con el umbral original, la predicción era {original_class}.")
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
        if (share_case and (submitted or just_loaded or threshold_changed)) or st.button("Explicar este resultado con Groq"):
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
    st.caption(f"Umbral activo de {pct(threshold, 2)} en 2.939 registros de prueba. El umbral original "
               f"de {pct(reference, 2)} se eligió para alcanzar el 90 % de sensibilidad en entrenamiento. "
               "El AUC resume todos los umbrales y permanece constante.")
    for column, (name, value) in zip(st.columns(5), (
        ("AUC-ROC", f"{report['auc']:.3f}".replace(".", ",")),
        ("Sensibilidad", pct(sensitivity)), ("Especificidad", pct(specificity)),
        ("Valor predictivo negativo", pct(npv)), ("Valor predictivo positivo", pct(ppv)),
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
        point = pd.DataFrame([{"Falsos positivos": 1 - specificity, "Sensibilidad": sensitivity,
                               "Umbral": threshold}])
        marker = alt.Chart(point).mark_circle(size=140, color="#e65c44", stroke="white", opacity=1).encode(
            **encoding, tooltip=[alt.Tooltip(f"{name}:Q", format=".2%") for name in point.columns])
        st.altair_chart(chart + marker, use_container_width=True)
        st.caption("El punto coral señala el umbral activo.")
    with right:
        st.subheader("Matriz de confusión")
        matrix = pd.DataFrame([
            dict(Real=real, Predicción=pred, Registros=count, Fracción=count / sum(row),
                 Texto=f"{count} · {pct(count / sum(row))}")
            for real, row in zip(["Negativa", "Positiva"], cm)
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
    st.write(f"El {pct((tn + fn) / report['n_test'])} quedó por debajo del umbral. "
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
    if share_case and st.session_state.get("result"):
        st.caption("El asistente tiene el contexto del último cálculo.")
    else:
        st.caption("Para incluir el último caso en la conversación, activa la explicación automática.")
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
