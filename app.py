from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Оценка стоимости авто", layout="wide")


@st.cache_resource
def load_model():
    with (ROOT / "car_model.pickle").open("rb") as file:
        return pickle.load(file)


def prepare_input(frame, bundle):
    columns = bundle["input_columns"]
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"В CSV отсутствуют столбцы: {', '.join(missing)}.")
    if frame.empty:
        raise ValueError("Добавьте в CSV хотя бы одну строку с данными.")

    features = frame[columns].copy()
    for column in bundle["numeric_columns"]:
        original = features[column]
        if column in {"mileage", "engine", "max_power"}:
            values = original.astype("string").str.extract(
                r"^\s*(\d+(?:\.\d+)?)\s*(?:kmpl|km/kg|cc|bhp)?\s*$",
                flags=2,
                expand=False,
            )
        else:
            values = original
        numeric = pd.to_numeric(values, errors="coerce").astype(float)
        invalid = original.notna() & ~np.isfinite(numeric)
        if invalid.any():
            rows = ", ".join(str(row + 2) for row in features.index[invalid][:5])
            raise ValueError(f"Некорректное число в {column}, строки CSV {rows}.")
        features[column] = numeric

    cat_columns = [column for column in columns if column not in bundle["numeric_columns"]]
    for column in cat_columns:
        features[column] = features[column].astype("string").str.strip()
        if (features[column].isna() | features[column].eq("")).any():
            raise ValueError(f"Заполните категориальный столбец {column}.")
    return features


def predict_file(file, bundle):
    frame = pd.read_csv(file)
    features = prepare_input(frame, bundle)
    encoder = bundle["pipeline"].named_steps["features"].named_transformers_["category"]
    unknown = [
        f"{column}: {', '.join(map(str, values[:5]))}"
        for column, categories in zip(encoder.feature_names_in_, encoder.categories_)
        if len(values := features.loc[~features[column].isin(categories), column].unique())
    ]
    if unknown:
        st.warning("Категорий не было при обучении. " + " · ".join(unknown))
    return frame.assign(predicted_price=bundle["pipeline"].predict(features).round(2))


bundle = load_model()
st.title("Оценка стоимости автомобиля")
prediction_tab, eda_tab, weights_tab = st.tabs(["Прогноз", "Данные", "Коэффициенты"])

with prediction_tab:
    st.write("Загрузите CSV с характеристиками автомобилей, чтобы получить прогноз цены для каждой строки.")
    st.download_button("Скачать пример CSV", (ROOT / "example.csv").read_bytes(),
                       file_name="example.csv", mime="text/csv")
    st.caption("Поля CSV — " + ", ".join(bundle["input_columns"]) + ".")
    uploaded = st.file_uploader("CSV с автомобилями", type="csv")
    if uploaded is not None:
        try:
            result = predict_file(uploaded, bundle)
        except (ValueError, UnicodeDecodeError) as error:
            st.error(str(error))
        else:
            st.dataframe(result, hide_index=True)
            st.download_button("Скачать прогнозы", result.to_csv(index=False),
                               file_name="predictions.csv", mime="text/csv")
            if result["predicted_price"].le(0).any():
                st.warning("Для некоторых характеристик линейная модель дала неположительную цену.")

with eda_tab:
    eda = bundle["eda"]
    first, second = st.columns(2)
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.hist(np.log10(eda["selling_price"]), bins=32, color="#277a72")
    axis.set(title="Распределение цен", xlabel="log₁₀ цены", ylabel="Количество авто")
    first.pyplot(fig)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(6, 4))
    for label, rows in eda.groupby("transmission"):
        axis.scatter(rows["max_power"], rows["selling_price"], s=10, alpha=0.25, label=label)
    axis.set(title="Мощность и цена", xlabel="Мощность (bhp)", ylabel="Цена", yscale="log")
    axis.legend()
    second.pyplot(fig)
    st.caption(f"Графики построены по тренировочной выборке из {len(eda):,} автомобилей.")

with weights_tab:
    st.caption("Вес числового признака соответствует изменению на одно стандартное отклонение. "
               "Вес категории показывает отличие от базовой категории того же признака.")
    weights = bundle["weights"]
    count = st.slider("Количество показанных коэффициентов", 1, len(weights), min(len(weights), 15))
    top = weights.loc[weights.abs().nlargest(count).index].sort_values()
    fig, axis = plt.subplots(figsize=(9, max(3, 0.3 * count)))
    axis.barh(top.index, top, color=np.where(top >= 0, "#277a72", "#ad6047"))
    axis.axvline(0, color="grey", linewidth=1)
    axis.set_xlabel("Изменение прогноза в единицах цены")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
