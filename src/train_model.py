# -*- coding: utf-8 -*-
"""
train_model.py
- 상권·업종별 예상 월매출(당월_매출_금액)을 예측하는 회귀 모델 학습
- 우선순위: LightGBM -> XGBoost -> RandomForest (설치 안 된 경우 자동 fallback)
- 평가지표: MAE, RMSE, R2, MAPE
- 검증: 랜덤 split + 시간 기반 split(과거 분기 학습 -> 최근 분기 테스트)
- feature importance 출력 및 시각화
- 학습된 모델을 models/sales_model.pkl 로 저장
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

from utils import print_section, clean_numeric_column

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "sales_model.pkl")
FIG_PATH = os.path.join(BASE_DIR, "models", "feature_importance.png")

TARGET_COL = "당월_매출_금액"

CATEGORICAL_FEATURES = [
    "상권_구분_코드_명", "자치구_코드_명", "행정동_코드_명", "서비스_업종_코드_명",
]

NUMERIC_FEATURES = [
    "총_유동인구_수", "남성_유동인구_수", "여성_유동인구_수",
    "연령대_20_유동인구_수", "연령대_30_유동인구_수",
    "연령대_40_유동인구_수", "연령대_50_유동인구_수",
    "금요일_유동인구_수", "토요일_유동인구_수",
    "점포_수", "개업_율", "폐업_률", "프랜차이즈_점포_수",
    "경쟁강도", "점포당_유동인구",
]


# ------------------------------------------------------------------
# 모델 선택 (fallback 로직)
# ------------------------------------------------------------------
def get_model():
    """
    우선순위: LightGBM -> XGBoost -> RandomForest
    설치되지 않은 패키지는 건너뛰고 다음 후보로 넘어간다.
    반환: (model_instance, model_name)
    """
    try:
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbosity=-1,
        )
        return model, "LightGBM"
    except ImportError:
        print("  [안내] lightgbm 미설치 -> xgboost로 시도합니다.")

    try:
        from xgboost import XGBRegressor
        model = XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            random_state=42,
            verbosity=0,
        )
        return model, "XGBoost"
    except ImportError:
        print("  [안내] xgboost 미설치 -> RandomForest로 fallback 합니다.")

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    )
    return model, "RandomForest"


# ------------------------------------------------------------------
# 전처리 (인코딩)
# ------------------------------------------------------------------
def prepare_features(df: pd.DataFrame):
    """
    범주형 컬럼은 LabelEncoder로 인코딩, 수치형은 결측치/무한대 처리.
    존재하지 않는 컬럼은 자동으로 제외한다.
    반환: X(DataFrame), y(Series), used_features(list), encoders(dict)
    """
    df = df.copy()

    if TARGET_COL not in df.columns:
        raise ValueError(f"타깃 컬럼 '{TARGET_COL}'이 데이터에 없습니다. feature_engineering 결과를 확인하세요.")

    df = df.dropna(subset=[TARGET_COL])
    df = df[df[TARGET_COL] > 0]  # 매출 0 이하(결측 대체값)는 학습에서 제외

    used_categorical = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    used_numeric = [c for c in NUMERIC_FEATURES if c in df.columns]

    missing = set(CATEGORICAL_FEATURES + NUMERIC_FEATURES) - set(used_categorical + used_numeric)
    if missing:
        print(f"  [경고] 다음 feature 컬럼이 없어 학습에서 제외합니다: {sorted(missing)}")

    encoders = {}
    for col in used_categorical:
        df[col] = df[col].astype(str).fillna("결측")
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    for col in used_numeric:
        df[col] = clean_numeric_column(df[col])

    used_features = used_categorical + used_numeric
    X = df[used_features]
    y = df[TARGET_COL]

    return X, y, used_features, encoders, df


# ------------------------------------------------------------------
# 평가 지표
# ------------------------------------------------------------------
def evaluate(y_true, y_pred) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    nonzero_mask = y_true_arr != 0
    if nonzero_mask.sum() > 0:
        mape = np.mean(
            np.abs((y_true_arr[nonzero_mask] - y_pred_arr[nonzero_mask]) / y_true_arr[nonzero_mask])
        ) * 100
    else:
        mape = np.nan

    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}


def print_metrics(title: str, metrics: dict):
    print(f"\n[{title}]")
    print(f"  MAE  : {metrics['MAE']:,.0f} 원")
    print(f"  RMSE : {metrics['RMSE']:,.0f} 원")
    print(f"  R2   : {metrics['R2']:.4f}")
    if not np.isnan(metrics["MAPE"]):
        print(f"  MAPE : {metrics['MAPE']:.2f} %")
    else:
        print("  MAPE : 계산 불가 (매출 0 값 존재)")


# ------------------------------------------------------------------
# Feature Importance
# ------------------------------------------------------------------
def get_feature_importance(model, feature_names, model_name: str) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        importances = np.zeros(len(feature_names))

    imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    imp_df = imp_df.sort_values("importance", ascending=False).reset_index(drop=True)
    return imp_df


def plot_feature_importance(imp_df: pd.DataFrame, save_path: str = FIG_PATH, top_n: int = 15):
    top = imp_df.head(top_n).iloc[::-1]
    plt.figure(figsize=(8, max(4, len(top) * 0.4)))
    plt.barh(top["feature"], top["importance"], color="#3B82F6")
    plt.xlabel("Importance")
    plt.title("Feature Importance (Top {})".format(top_n))
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Feature importance 그래프 저장: {save_path}")


# ------------------------------------------------------------------
# 시간 기반 검증
# ------------------------------------------------------------------
def time_based_split(df: pd.DataFrame):
    """
    기준_년_코드, 기준_분기_코드가 있으면 가장 최근 (년,분기) 조합을 테스트셋으로,
    나머지를 학습셋으로 분리한다. 없으면 None, None 반환.
    """
    if "기준_년_코드" not in df.columns or "기준_분기_코드" not in df.columns:
        return None, None

    time_key = df["기준_년_코드"] * 10 + df["기준_분기_코드"]
    latest = time_key.max()

    if time_key.nunique() < 2:
        return None, None  # 시점이 1개뿐이면 시간기반 분리 불가

    test_mask = time_key == latest
    train_df = df[~test_mask]
    test_df = df[test_mask]

    if len(train_df) == 0 or len(test_df) == 0:
        return None, None

    return train_df, test_df


# ------------------------------------------------------------------
# 메인 학습 함수
# ------------------------------------------------------------------
def train(df: pd.DataFrame, save_model: bool = True):
    print_section("모델 학습 시작")

    X, y, used_features, encoders, full_df = prepare_features(df)
    print(f"  사용 feature 수: {len(used_features)}개")
    print(f"  학습 가능 샘플 수: {len(X)}개")

    if len(X) < 20:
        raise ValueError("학습 가능한 샘플 수가 너무 적습니다 (20건 미만). 데이터를 확인해주세요.")

    # ---- 1) 랜덤 split ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model, model_name = get_model()
    print(f"\n  선택된 모델: {model_name}")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    random_metrics = evaluate(y_test, y_pred)
    print_metrics(f"{model_name} - 랜덤 Split 성능", random_metrics)

    # ---- 2) 시간 기반 split ----
    time_metrics = None
    train_df_time, test_df_time = time_based_split(full_df)
    if train_df_time is not None:
        X_tr_t = train_df_time[used_features]
        y_tr_t = train_df_time[TARGET_COL]
        X_te_t = test_df_time[used_features]
        y_te_t = test_df_time[TARGET_COL]

        time_model, _ = get_model()
        time_model.fit(X_tr_t, y_tr_t)
        y_pred_t = time_model.predict(X_te_t)
        time_metrics = evaluate(y_te_t, y_pred_t)
        print_metrics(f"{model_name} - 시간 기반 Split 성능 (과거->최근 분기 예측)", time_metrics)
    else:
        print("\n  [안내] 기준_년_코드/기준_분기_코드가 부족해 시간 기반 검증을 건너뜁니다.")

    # ---- Feature Importance ----
    imp_df = get_feature_importance(model, used_features, model_name)
    print("\n[Feature Importance Top 10]")
    print(imp_df.head(10).to_string(index=False))
    plot_feature_importance(imp_df)

    # ---- 전체 데이터로 최종 재학습 (실서비스 예측용) ----
    final_model, _ = get_model()
    final_model.fit(X, y)

    bundle = {
        "model": final_model,
        "model_name": model_name,
        "encoders": encoders,
        "features": used_features,
        "categorical_features": [c for c in CATEGORICAL_FEATURES if c in used_features],
        "numeric_features": [c for c in NUMERIC_FEATURES if c in used_features],
        "target": TARGET_COL,
        "random_split_metrics": random_metrics,
        "time_split_metrics": time_metrics,
        "feature_importance": imp_df,
    }

    if save_model:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(bundle, MODEL_PATH)
        print(f"\n  모델 저장 완료: {MODEL_PATH}")

    return bundle


def load_model(path: str = MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"저장된 모델이 없습니다: {path}\n먼저 train_model.py 를 실행해 모델을 학습시켜주세요.")
    return joblib.load(path)


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from data_loader import load_all_data
    from preprocess import preprocess_all
    from feature_engineering import build_feature_table

    raw = load_all_data()
    processed = preprocess_all(raw)
    feature_df = build_feature_table(
        processed["sales"], processed["population"], processed["store"], processed["area"]
    )
    train(feature_df)
