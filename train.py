import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
    StackingRegressor
)
from sklearn.linear_model import Ridge


# =========================
# 1. Загрузка данных
# =========================
DATA_PATH = "genz_mental_wellness_synthetic_dataset.csv"

df = pd.read_csv(DATA_PATH)

print("Колонки датасета:")
print(df.columns.tolist())
print()


# =========================
# 2. Feature engineering
# =========================
# Feature engineering = создание новых признаков из существующих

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


# =========================
# 3. Признаки и цель
# =========================
feature_columns = [
    "Age",
    "Gender",
    "Country",
    "Student_Working_Status",
    "Daily_Social_Media_Hours",
    "Screen_Time_Hours",
    "Night_Scrolling_Frequency",
    "Online_Gaming_Hours",
    "Content_Type_Preference",
    "Exercise_Frequency_per_Week",
    "Daily_Sleep_Hours",
    "Caffeine_Intake_Cups",
    "Study_Work_Hours_per_Day",
    "Overthinking_Score",
    "Anxiety_Score",
    "Mood_Stability_Score",
    "Social_Comparison_Index",
    "Sleep_Quality_Score",
    "Motivation_Level",
    "Emotional_Fatigue_Score",
    "Digital_Overload",
    "Sleep_Deficit",
    "Activity_Score",
    "Stress_Load",
    "Recovery_Score",
]

target_column = "Wellbeing_Index"

X = df[feature_columns]
y = df[target_column]


# =========================
# 4. Делим признаки на типы
# =========================
categorical_features = [
    "Gender",
    "Country",
    "Student_Working_Status",
    "Night_Scrolling_Frequency",
    "Content_Type_Preference",
]

numeric_features = [col for col in feature_columns if col not in categorical_features]


# =========================
# 5. Препроцессинг
# =========================
# Preprocessing = подготовка данных перед подачей в модель

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)


# =========================
# 6. Разделение на train/test
# =========================
# train = данные для обучения
# test = данные для проверки качества

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# =========================
# 7. Метастек
# =========================
# Идея:
# несколько базовых моделей делают свои прогнозы
# мета-модель учится объединять их в более точный итоговый прогноз

base_models = [
    ("rf", RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )),
    ("gbr", GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        random_state=42
    )),
    ("etr", ExtraTreesRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
]

meta_model = Ridge(alpha=1.0)

stacking_regressor = StackingRegressor(
    estimators=base_models,
    final_estimator=meta_model,
    cv=5,
    n_jobs=-1,
    passthrough=False
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", stacking_regressor)
])

model.fit(X_train, y_train)


# =========================
# 8. Оценка качества
# =========================
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("=== Регрессия: Wellbeing_Index (MetaStack) ===")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2:   {r2:.4f}")
print()


# =========================
# 9. Правило перевода Wellbeing -> Burnout_Risk
# =========================
# Логика:
# высокий wellbeing -> низкий риск выгорания
# средний wellbeing -> средний риск
# низкий wellbeing -> высокий риск

def burnout_from_wellbeing(score: float) -> str:
    if score >= 7.0:
        return "Low"
    elif score >= 4.0:
        return "Medium"
    else:
        return "High"


# Проверим, как распределяются классы на реальных данных
predicted_burnout = [burnout_from_wellbeing(v) for v in y_pred]
burnout_distribution = pd.Series(predicted_burnout).value_counts().to_dict()

print("=== Распределение Burnout_Risk на test по предсказанному wellbeing ===")
print(burnout_distribution)
print()


# =========================
# 10. Сохранение модели
# =========================
joblib.dump(model, "wellbeing_model.pkl")
print("Сохранена модель: wellbeing_model.pkl")


# =========================
# 11. Сохранение метрик
# =========================
metrics = {
    "target": "Wellbeing_Index",
    "model_type": "StackingRegressor",
    "base_models": [
        "RandomForestRegressor",
        "GradientBoostingRegressor",
        "ExtraTreesRegressor"
    ],
    "meta_model": "Ridge",
    "stacking_cv": 5,
    "mae": float(mae),
    "rmse": float(rmse),
    "r2": float(r2),
    "burnout_rule": {
        "Low": "Wellbeing_Index >= 7.0",
        "Medium": "4.0 <= Wellbeing_Index < 7.0",
        "High": "Wellbeing_Index < 4.0"
    },
    "predicted_burnout_distribution_on_test": burnout_distribution
}

with open("metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=4)

print("Сохранены метрики: metrics.json")


# =========================
# 12. Информация о стекинге
# =========================
print("=== Состав метастека ===")
print("Базовые модели:")
for name, estimator in base_models:
    print(f"- {name}: {estimator.__class__.__name__}")

print(f"Мета-модель: {meta_model.__class__.__name__}")
print("Feature importance для всего стекинга напрямую не рассчитывается.")
print("Для интерпретации лучше потом добавить permutation importance или SHAP.")