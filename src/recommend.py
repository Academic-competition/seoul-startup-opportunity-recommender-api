# -*- coding: utf-8 -*-
"""
recommend.py
- 업종 선택 시 해당 업종의 모든 상권에 대해 창업기회점수를 계산
- 전략(균형형/고매출형/저경쟁형/안정형)에 따라 가중치를 다르게 적용
- Top N 상권 추천 + 규칙 기반 추천 이유 / 리스크 문장 생성

창업기회점수 = 예상매출점수*w1 + 유동인구점수*w2 + 경쟁완화점수*w3 + 폐업위험점수*(-w4)
"""

import numpy as np
import pandas as pd

from utils import normalize_0_100, print_section
from train_model import TARGET_COL

STRATEGY_WEIGHTS = {
    "균형형": {"sales": 0.40, "population": 0.25, "competition": 0.20, "risk": -0.15},
    "고매출형": {"sales": 0.60, "population": 0.20, "competition": 0.10, "risk": -0.10},
    "저경쟁형": {"sales": 0.30, "population": 0.20, "competition": 0.40, "risk": -0.10},
    "안정형": {"sales": 0.30, "population": 0.20, "competition": 0.20, "risk": -0.30},
}

DISPLAY_COLUMNS = [
    "순위", "상권명", "자치구명", "행정동명", "상권_구분", "업종명",
    "예상_월매출", "총_유동인구", "20_30대_유동인구_비율", "점포_수",
    "점포당_유동인구", "경쟁강도", "폐업률", "프랜차이즈_비율",
    "창업기회점수", "추천_이유",
]


def get_latest_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """상권x업종 별로 가장 최근 (년,분기) 데이터 한 건만 남긴다."""
    df = df.copy()
    if "기준_년_코드" in df.columns and "기준_분기_코드" in df.columns:
        df["_시점"] = df["기준_년_코드"] * 10 + df["기준_분기_코드"]
        group_keys = [c for c in ["상권_코드", "서비스_업종_코드_명"] if c in df.columns]
        if group_keys:
            df = df.sort_values("_시점").drop_duplicates(subset=group_keys, keep="last")
        df = df.drop(columns=["_시점"])
    return df


def predict_sales(df: pd.DataFrame, model_bundle: dict) -> pd.Series:
    """저장된 모델 번들을 이용해 예상 매출을 예측한다."""
    model = model_bundle["model"]
    encoders = model_bundle["encoders"]
    features = model_bundle["features"]
    categorical_features = model_bundle["categorical_features"]

    X = df.copy()
    for col in features:
        if col not in X.columns:
            X[col] = 0

    for col in categorical_features:
        le = encoders.get(col)
        if le is None:
            continue
        X[col] = X[col].astype(str).fillna("결측")
        known = set(le.classes_)
        # 학습 시 없던 카테고리(미지의 상권/업종)는 가장 흔한 클래스로 대체
        X[col] = X[col].apply(lambda v: v if v in known else le.classes_[0])
        X[col] = le.transform(X[col])

    for col in features:
        if col not in categorical_features:
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)

    preds = model.predict(X[features])
    preds = np.clip(preds, a_min=0, a_max=None)
    return pd.Series(preds, index=df.index)


def calculate_opportunity_score(df: pd.DataFrame, strategy: str = "균형형") -> pd.DataFrame:
    """
    df에는 다음 컬럼이 있어야 한다:
      예상매출점수, 유동인구점수, 경쟁완화점수, 폐업위험점수
    전략별 가중치를 적용해 창업기회점수(0~100)를 계산한다.
    """
    if strategy not in STRATEGY_WEIGHTS:
        raise ValueError(f"알 수 없는 전략입니다: {strategy}. 가능한 값: {list(STRATEGY_WEIGHTS.keys())}")

    w = STRATEGY_WEIGHTS[strategy]
    df = df.copy()

    raw_score = (
        df["예상매출점수"] * w["sales"]
        + df["유동인구점수"] * w["population"]
        + df["경쟁완화점수"] * w["competition"]
        + df["폐업위험점수"] * w["risk"]
    )

    # 음수 가중치가 있어 범위를 벗어날 수 있으므로 다시 0~100으로 정규화
    df["창업기회점수"] = normalize_0_100(raw_score)
    return df


def _reason_sentence(row, mean_row) -> str:
    """상권 지표를 평균과 비교해서 규칙 기반 추천 이유/리스크 문장을 생성한다."""
    sentences = []

    if row["예상매출점수"] >= mean_row["예상매출점수"]:
        sentences.append("이 상권은 예상 매출이 평균 대비 높아 기본 수요가 충분한 것으로 판단됩니다.")
    if row["유동인구점수"] >= mean_row["유동인구점수"]:
        sentences.append("총 유동인구가 많아 잠재 고객 수가 풍부합니다.")
    if row["경쟁완화점수"] >= mean_row["경쟁완화점수"]:
        sentences.append("점포당 유동인구가 높아 동일 업종 경쟁 부담이 상대적으로 낮습니다.")
    else:
        sentences.append("다만 동일 업종 점포 수가 많아 차별화 전략이 필요합니다.")
    if "20_30대_유동인구_비율" in row and row["20_30대_유동인구_비율"] >= mean_row.get("20_30대_유동인구_비율", 0):
        sentences.append("20~30대 유동인구 비율이 높아 젊은 고객층을 타깃으로 한 업종에 적합합니다.")
    if row["폐업위험점수"] <= mean_row["폐업위험점수"]:
        sentences.append("폐업률이 평균보다 낮아 안정성이 높은 상권으로 판단됩니다.")
    else:
        sentences.append("다만 폐업률이 평균보다 높아 신중한 접근이 필요합니다.")

    return " ".join(sentences)


def _rename_for_display(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "상권_코드_명": "상권명",
        "자치구_코드_명": "자치구명",
        "행정동_코드_명": "행정동명",
        "상권_구분_코드_명": "상권_구분",
        "서비스_업종_코드_명": "업종명",
        "예상_매출": "예상_월매출",
        "총_유동인구_수": "총_유동인구",
        "점포_수": "점포_수",
        "폐업_률": "폐업률",
    }
    return df.rename(columns=rename_map)


def recommend_top_n(feature_df: pd.DataFrame, model_bundle: dict,
                     service_type: str, strategy: str = "균형형",
                     top_n: int = 5, verbose: bool = True) -> pd.DataFrame:
    """
    업종(service_type)을 선택하면 전체 상권에 대해 창업기회점수를 계산하고 Top N을 반환한다.
    """
    if verbose:
        print_section(f"추천 계산: 업종='{service_type}', 전략='{strategy}', Top {top_n}")

    if "서비스_업종_코드_명" not in feature_df.columns:
        raise ValueError("데이터에 '서비스_업종_코드_명' 컬럼이 없어 업종별 추천이 불가합니다.")

    subset = feature_df[feature_df["서비스_업종_코드_명"] == service_type].copy()
    if subset.empty:
        raise ValueError(f"'{service_type}' 업종에 해당하는 데이터가 없습니다.")

    subset = get_latest_snapshot(subset)

    # 1) 예상 매출 예측
    subset["예상_매출"] = predict_sales(subset, model_bundle)

    # 2) 예상매출점수 (업종 내 상대 비교를 위해 subset 기준으로 정규화)
    subset["예상매출점수"] = normalize_0_100(subset["예상_매출"])

    # 3) 나머지 점수들도 subset(같은 업종끼리) 기준으로 재정규화하여 상대 비교력 확보
    if "총_유동인구_수" in subset.columns:
        subset["유동인구점수"] = normalize_0_100(subset["총_유동인구_수"])
    if "점포당_유동인구" in subset.columns:
        subset["경쟁완화점수"] = normalize_0_100(subset["점포당_유동인구"])
    if "폐업_률" in subset.columns:
        subset["폐업위험점수"] = normalize_0_100(subset["폐업_률"])

    # 4) 창업기회점수 계산
    subset = calculate_opportunity_score(subset, strategy=strategy)

    # 5) 추천 이유 생성 (subset 평균 대비 비교)
    mean_row = subset[["예상매출점수", "유동인구점수", "경쟁완화점수", "폐업위험점수",
                        "20_30대_유동인구_비율"]].mean()
    subset["추천_이유"] = subset.apply(lambda r: _reason_sentence(r, mean_row), axis=1)

    # 6) Top N 정렬
    subset = subset.sort_values("창업기회점수", ascending=False).head(top_n).reset_index(drop=True)
    subset["순위"] = subset.index + 1

    subset = _rename_for_display(subset)

    # 최종 표시용 컬럼만 정리 (없는 컬럼은 생성해서 NaN 방지)
    for col in DISPLAY_COLUMNS:
        if col not in subset.columns:
            subset[col] = np.nan

    result = subset[DISPLAY_COLUMNS + [c for c in ["상권_코드", "엑스좌표_값", "와이좌표_값"] if c in subset.columns]]

    if verbose:
        print(f"  추천 완료: {len(result)}개 상권")

    return result
