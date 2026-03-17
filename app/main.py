import json
import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel


app = FastAPI(title="Gen Z Mental Wellness API")


# =========================
# Загрузка модели
# =========================
wellbeing_model = joblib.load("wellbeing_model.pkl")


# =========================
# Схема входных данных
# =========================
class UserInput(BaseModel):
    Age: int
    Gender: str
    Country: str
    Student_Working_Status: str
    Daily_Social_Media_Hours: float
    Screen_Time_Hours: float
    Night_Scrolling_Frequency: str
    Online_Gaming_Hours: float
    Content_Type_Preference: str
    Exercise_Frequency_per_Week: int
    Daily_Sleep_Hours: float
    Caffeine_Intake_Cups: int
    Study_Work_Hours_per_Day: float
    Overthinking_Score: float
    Anxiety_Score: float
    Mood_Stability_Score: float
    Social_Comparison_Index: float
    Sleep_Quality_Score: float
    Motivation_Level: float
    Emotional_Fatigue_Score: float


# =========================
# Feature engineering для 1 пользователя
# =========================
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["Digital_Overload"] = (
        df["Daily_Social_Media_Hours"]
        + df["Screen_Time_Hours"]
        + df["Online_Gaming_Hours"]
    )

    df["Sleep_Deficit"] = (8 - df["Daily_Sleep_Hours"]).clip(lower=0)

    df["Activity_Score"] = df["Exercise_Frequency_per_Week"] / 7

    df["Stress_Load"] = (
        df["Overthinking_Score"]
        + df["Anxiety_Score"]
        + df["Emotional_Fatigue_Score"]
    ) / 3

    df["Recovery_Score"] = (
        df["Daily_Sleep_Hours"]
        + df["Sleep_Quality_Score"]
        + df["Motivation_Level"]
        + df["Mood_Stability_Score"]
    ) / 4

    return df


# =========================
# Преобразование wellbeing в burnout
# =========================
def burnout_from_wellbeing(score: float) -> str:
    if score >= 7.0:
        return "Low"
    elif score >= 4.0:
        return "Medium"
    else:
        return "High"


# =========================
# Текстовое пояснение
# =========================
def wellbeing_comment(score: float) -> str:
    if score >= 7.0:
        return "Высокий уровень субъективного благополучия."
    elif score >= 4.0:
        return "Средний уровень субъективного благополучия."
    else:
        return "Пониженный уровень субъективного благополучия."


# =========================
# Рекомендации
# =========================
def generate_recommendations(data: dict, wellbeing_score: float) -> list[str]:
    recommendations = []

    if data["Daily_Sleep_Hours"] < 7:
        recommendations.append("Увеличить продолжительность сна до 7–8 часов в сутки.")

    if data["Sleep_Quality_Score"] < 5:
        recommendations.append("Обратить внимание на качество сна: сократить ночное использование телефона и нормализовать режим.")

    if data["Screen_Time_Hours"] > 8:
        recommendations.append("Снизить общее экранное время в течение дня.")

    if data["Daily_Social_Media_Hours"] > 4:
        recommendations.append("Сократить время, проводимое в социальных сетях.")

    if data["Online_Gaming_Hours"] > 4:
        recommendations.append("Снизить длительность игровых сессий и перераспределить время на восстановление.")

    if data["Exercise_Frequency_per_Week"] < 3:
        recommendations.append("Добавить физическую активность минимум 3 раза в неделю.")

    if data["Caffeine_Intake_Cups"] > 3:
        recommendations.append("Снизить потребление кофеина, особенно во второй половине дня.")

    if data["Overthinking_Score"] > 7:
        recommendations.append("Использовать техники снижения навязчивых мыслей: дневник мыслей, дыхательные практики, планирование.")

    if data["Anxiety_Score"] > 7:
        recommendations.append("Уделить внимание снижению тревожности: режим дня, отдых, ограничение информационной перегрузки.")

    if data["Emotional_Fatigue_Score"] > 7:
        recommendations.append("Добавить периоды эмоционального восстановления и снизить перегрузку.")

    if data["Social_Comparison_Index"] > 7:
        recommendations.append("Снизить частоту социального сравнения, особенно при активном использовании социальных сетей.")

    if data["Study_Work_Hours_per_Day"] > 10:
        recommendations.append("Пересмотреть учебную или рабочую нагрузку и добавить регулярные перерывы.")

    if wellbeing_score < 4:
        recommendations.append("Рекомендуется уделить особое внимание восстановлению режима сна, отдыха и психоэмоциональной разгрузке.")

    if not recommendations:
        recommendations.append("Показатели выглядят достаточно сбалансированными. Рекомендуется сохранять текущий режим.")

    return recommendations


# =========================
# Эндпоинты
# =========================
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    return {
        "prediction_target": "Wellbeing_Index",
        "burnout_logic": {
            "Low": "Wellbeing_Index >= 7.0",
            "Medium": "4.0 <= Wellbeing_Index < 7.0",
            "High": "Wellbeing_Index < 4.0"
        },
        "model_type": "RandomForestRegressor"
    }


@app.get("/metrics")
def metrics():
    with open("metrics.json", "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/predict")
def predict(user_input: UserInput):
    data = user_input.model_dump()

    df = pd.DataFrame([data])
    df = build_features(df)

    wellbeing_prediction = float(wellbeing_model.predict(df)[0])
    burnout_prediction = burnout_from_wellbeing(wellbeing_prediction)

    return {
        "predicted_wellbeing_index": round(wellbeing_prediction, 3),
        "predicted_burnout_risk": burnout_prediction,
        "wellbeing_comment": wellbeing_comment(wellbeing_prediction),
        "recommendations": generate_recommendations(data, wellbeing_prediction)
    }