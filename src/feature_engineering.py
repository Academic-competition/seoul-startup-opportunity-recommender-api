# -*- coding: utf-8 -*-
"""
feature_engineering.py
- 매출 + 유동인구 + 점포 + 상권영역 데이터 병합
- 파생 feature 생성 (경쟁강도, 유동인구 비율, 점수화 지표 등)
- 결측치 / 무한대 / 0나눗셈 안전 처리
"""

import numpy as np
import pandas as pd

from utils import safe_divide, normalize_0_100, clean_numeric_column, print_section


# ------------------------------------------------------------------
# 1. 데이터 병합
# ------------------------------------------------------------------
def merge_datasets(sales: pd.DataFrame, population: pd.DataFrame,
                    store: pd.DataFrame, area: pd.DataFrame,
                    verbose: bool = True) -> pd.DataFrame:
    """
    병합 순서:
      1) 매출 + 유동인구  : [기준_년_코드, 기준_분기_코드, 상권_코드]
      2) + 점포            : [기준_년_코드, 기준_분기_코드, 상권_코드, 서비스_업종_코드(or 명)]
      3) + 상권 영역       : [상권_코드]
    데이터가 없는 경우 해당 병합 단계는 건너뛰고 경고를 출력한다.
    """
    if verbose:
        print_section("데이터 병합")

    if sales is None:
        raise ValueError("매출(sales) 데이터가 없어 병합을 진행할 수 없습니다. (y값 원천 데이터)")

    df = sales.copy()

    # 1) + 유동인구
    pop_keys = [c for c in ["기준_년_코드", "기준_분기_코드", "상권_코드"] if c in df.columns and population is not None and c in population.columns]
    if population is not None and len(pop_keys) >= 1:
        df = df.merge(population, on=pop_keys, how="left", suffixes=("", "_pop"))
        if verbose:
            print(f"[병합] 매출 + 유동인구 -> shape={df.shape}, key={pop_keys}")
    else:
        print("[경고] 유동인구 데이터를 병합하지 못했습니다. (키 불일치 또는 데이터 없음)")

    # 2) + 점포 (업종 코드 우선, 없으면 업종명으로)
    if store is not None:
        store_key_candidates = ["기준_년_코드", "기준_분기_코드", "상권_코드"]
        service_key = None
        for k in ["서비스_업종_코드", "서비스_업종_코드_명"]:
            if k in df.columns and k in store.columns:
                service_key = k
                break
        store_keys = [c for c in store_key_candidates if c in df.columns and c in store.columns]
        if service_key:
            store_keys.append(service_key)

        if len(store_keys) >= 1:
            df = df.merge(store, on=store_keys, how="left", suffixes=("", "_store"))
            if verbose:
                print(f"[병합] + 점포 -> shape={df.shape}, key={store_keys}")
        else:
            print("[경고] 점포 데이터를 병합하지 못했습니다. (키 불일치)")
    else:
        print("[경고] 점포 데이터가 없어 경쟁/폐업 관련 feature 생성이 제한됩니다.")

    # 3) + 상권 영역
    if area is not None and "상권_코드" in df.columns and "상권_코드" in area.columns:
        area_cols = [c for c in area.columns if c == "상권_코드" or c not in df.columns]
        df = df.merge(area[area_cols], on="상권_코드", how="left", suffixes=("", "_area"))
        if verbose:
            print(f"[병합] + 상권영역 -> shape={df.shape}")
    else:
        print("[경고] 상권 영역 데이터를 병합하지 못했습니다. (지도 시각화가 제한될 수 있음)")

    if verbose:
        print(f"\n[최종 병합 결과] shape={df.shape}")

    return df


# ------------------------------------------------------------------
# 2. 파생 Feature 생성
# ------------------------------------------------------------------
def _ensure_col(df: pd.DataFrame, col: str, default=0):
    if col not in df.columns:
        df[col] = default
    else:
        df[col] = clean_numeric_column(df[col])
    return df


def create_features(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    설계서 4번 항목의 12개 파생 feature를 생성한다.
    필요한 원본 컬럼이 없으면 0으로 채워 넣고 경고를 출력한다 (전체 파이프라인이 죽지 않도록).
    """
    if verbose:
        print_section("Feature Engineering")

    df = df.copy()

    required_base_cols = [
        "총_유동인구_수", "남성_유동인구_수", "여성_유동인구_수",
        "연령대_20_유동인구_수", "연령대_30_유동인구_수",
        "토요일_유동인구_수", "일요일_유동인구_수",
        "점포_수", "폐업_률", "프랜차이즈_점포_수",
        "당월_매출_금액",
    ]
    for col in required_base_cols:
        if col not in df.columns:
            print(f"  [경고] '{col}' 컬럼이 없어 0으로 채웁니다. 관련 feature 정확도가 낮아질 수 있습니다.")
        _ensure_col(df, col)

    # 1) 20~30대 유동인구 비율
    df["20_30대_유동인구_비율"] = safe_divide(
        df["연령대_20_유동인구_수"] + df["연령대_30_유동인구_수"], df["총_유동인구_수"]
    )

    # 2) 여성 유동인구 비율
    df["여성_유동인구_비율"] = safe_divide(df["여성_유동인구_수"], df["총_유동인구_수"])

    # 3) 주말 유동인구 비율
    df["주말_유동인구_비율"] = safe_divide(
        df["토요일_유동인구_수"] + df["일요일_유동인구_수"], df["총_유동인구_수"]
    )

    # 4) 점포당 유동인구
    df["점포당_유동인구"] = safe_divide(df["총_유동인구_수"], df["점포_수"])

    # 5) 경쟁강도 (점포 수 / 총 유동인구) - 값이 작을수록 경쟁이 낮음(=기회)
    df["경쟁강도"] = safe_divide(df["점포_수"], df["총_유동인구_수"])

    # 6) 프랜차이즈 비율
    df["프랜차이즈_비율"] = safe_divide(df["프랜차이즈_점포_수"], df["점포_수"])

    # 7) 점포당 매출
    df["점포당_매출"] = safe_divide(df["당월_매출_금액"], df["점포_수"])

    # 8) 상권 성장성: 동일 상권·업종 기준 전분기 대비 매출 증가율
    group_keys = [c for c in ["상권_코드", "서비스_업종_코드_명"] if c in df.columns]
    if group_keys and "기준_년_코드" in df.columns and "기준_분기_코드" in df.columns:
        df = df.sort_values(group_keys + ["기준_년_코드", "기준_분기_코드"])
        df["_이전_매출"] = df.groupby(group_keys)["당월_매출_금액"].shift(1)
        df["상권_성장성"] = safe_divide(
            df["당월_매출_금액"] - df["_이전_매출"], df["_이전_매출"]
        )
        df.drop(columns=["_이전_매출"], inplace=True)
    else:
        print("  [경고] 상권/업종/시점 키가 부족해 '상권_성장성'을 0으로 채웁니다.")
        df["상권_성장성"] = 0.0

    # 9) 폐업위험점수 (0~100), 폐업률이 높을수록 점수가 높음(=위험)
    df["폐업위험점수"] = normalize_0_100(df["폐업_률"])

    # 10) 유동인구점수 (0~100)
    df["유동인구점수"] = normalize_0_100(df["총_유동인구_수"])

    # 11) 경쟁완화점수 (0~100), 점포당 유동인구가 높을수록 경쟁 부담이 낮음 -> 점수 높음
    df["경쟁완화점수"] = normalize_0_100(df["점포당_유동인구"])

    # 12) 예상매출점수는 머신러닝 예측값 산출 이후(recommend.py 단계)에서 계산한다.
    #     여기서는 실제 매출 기준 참고용 점수만 생성해둔다.
    df["실제매출점수_참고용"] = normalize_0_100(df["당월_매출_금액"])

    # 최종 방어: 전체 수치형 컬럼 결측치/무한대 재처리
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = clean_numeric_column(df[col])

    if verbose:
        print(f"[Feature Engineering 완료] shape={df.shape}")
        new_features = [
            "20_30대_유동인구_비율", "여성_유동인구_비율", "주말_유동인구_비율",
            "점포당_유동인구", "경쟁강도", "프랜차이즈_비율", "점포당_매출",
            "상권_성장성", "폐업위험점수", "유동인구점수", "경쟁완화점수",
        ]
        print(f"  생성된 feature: {new_features}")

    return df


def build_feature_table(sales, population, store, area, verbose: bool = True) -> pd.DataFrame:
    """merge_datasets + create_features 를 한번에 수행하는 편의 함수."""
    merged = merge_datasets(sales, population, store, area, verbose=verbose)
    featured = create_features(merged, verbose=verbose)
    return featured
