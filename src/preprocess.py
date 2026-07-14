# -*- coding: utf-8 -*-
"""
preprocess.py
- 컬럼명 표준화 (실제 CSV 컬럼명 -> 기대 컬럼명 자동 매칭)
- 결측치 처리
- 이상치 처리 (IQR 기반 클리핑)
- 데이터 타입 변환
- 병합 전 기본 정리
"""

import numpy as np
import pandas as pd

from utils import build_column_mapping, rename_with_mapping, print_section

# ------------------------------------------------------------------
# 데이터셋별 기대 컬럼 정의 (서울시 상권분석서비스 기준)
# 실제 컬럼명이 다르면 utils.build_column_mapping 이 자동으로 유사 컬럼을 찾는다.
# ------------------------------------------------------------------
EXPECTED_COLUMNS = {
    "sales": [
        "기준_년_코드", "기준_분기_코드", "상권_코드", "상권_코드_명",
        "상권_구분_코드_명", "서비스_업종_코드", "서비스_업종_코드_명",
        "당월_매출_금액", "당월_매출_건수", "주중_매출_금액", "주말_매출_금액",
    ],
    "population": [
        "기준_년_코드", "기준_분기_코드", "상권_코드",
        "총_유동인구_수", "남성_유동인구_수", "여성_유동인구_수",
        "연령대_10_유동인구_수", "연령대_20_유동인구_수", "연령대_30_유동인구_수",
        "연령대_40_유동인구_수", "연령대_50_유동인구_수", "연령대_60_이상_유동인구_수",
        "월요일_유동인구_수", "화요일_유동인구_수", "수요일_유동인구_수",
        "목요일_유동인구_수", "금요일_유동인구_수", "토요일_유동인구_수", "일요일_유동인구_수",
    ],
    "store": [
        "기준_년_코드", "기준_분기_코드", "상권_코드", "상권_코드_명",
        "서비스_업종_코드", "서비스_업종_코드_명",
        "점포_수", "유사_업종_점포_수", "개업_점포_수", "개업_율",
        "폐업_점포_수", "폐업_률", "프랜차이즈_점포_수",
    ],
    "area": [
        "상권_코드", "상권_코드_명", "상권_구분_코드_명",
        "자치구_코드_명", "행정동_코드_명", "엑스좌표_값", "와이좌표_값", "영역_면적",
    ],
}

# 숫자형이어야 하는 컬럼(데이터셋 통합)
NUMERIC_HINT_KEYWORDS = [
    "코드", "금액", "건수", "인구_수", "점포_수", "율", "률", "좌표_값", "면적",
]

# 서울 열린데이터광장 Open API(api_loader.py)로 받은 원본은 컬럼명이 영문 필드 코드로
# 내려온다 (예: TRDAR_CD_NM). difflib 기반 유사도 매칭은 영문<->한글 사이에서
# 동작하지 않으므로, 실제 API 응답에서 확인된 필드 코드를 한글 기대 컬럼명으로
# 직접 매핑해둔다. (CSV를 직접 다운로드해 한글 컬럼명을 쓰는 경우는 그대로
# build_column_mapping의 유사도 매칭이 처리한다.)
API_COLUMN_ALIASES = {
    "sales": {
        "TRDAR_SE_CD": "상권_구분_코드",
        "TRDAR_SE_CD_NM": "상권_구분_코드_명",
        "TRDAR_CD": "상권_코드",
        "TRDAR_CD_NM": "상권_코드_명",
        "SVC_INDUTY_CD": "서비스_업종_코드",
        "SVC_INDUTY_CD_NM": "서비스_업종_코드_명",
        "THSMON_SELNG_AMT": "당월_매출_금액",
        "THSMON_SELNG_CO": "당월_매출_건수",
        "MDWK_SELNG_AMT": "주중_매출_금액",
        "WKEND_SELNG_AMT": "주말_매출_금액",
    },
    "population": {
        "TRDAR_SE_CD": "상권_구분_코드",
        "TRDAR_SE_CD_NM": "상권_구분_코드_명",
        "TRDAR_CD": "상권_코드",
        "TRDAR_CD_NM": "상권_코드_명",
        "TOT_FLPOP_CO": "총_유동인구_수",
        "ML_FLPOP_CO": "남성_유동인구_수",
        "FML_FLPOP_CO": "여성_유동인구_수",
        "AGRDE_10_FLPOP_CO": "연령대_10_유동인구_수",
        "AGRDE_20_FLPOP_CO": "연령대_20_유동인구_수",
        "AGRDE_30_FLPOP_CO": "연령대_30_유동인구_수",
        "AGRDE_40_FLPOP_CO": "연령대_40_유동인구_수",
        "AGRDE_50_FLPOP_CO": "연령대_50_유동인구_수",
        "AGRDE_60_ABOVE_FLPOP_CO": "연령대_60_이상_유동인구_수",
        "MON_FLPOP_CO": "월요일_유동인구_수",
        "TUES_FLPOP_CO": "화요일_유동인구_수",
        "WED_FLPOP_CO": "수요일_유동인구_수",
        "THUR_FLPOP_CO": "목요일_유동인구_수",
        "FRI_FLPOP_CO": "금요일_유동인구_수",
        "SAT_FLPOP_CO": "토요일_유동인구_수",
        "SUN_FLPOP_CO": "일요일_유동인구_수",
    },
    "store": {
        "TRDAR_SE_CD": "상권_구분_코드",
        "TRDAR_SE_CD_NM": "상권_구분_코드_명",
        "TRDAR_CD": "상권_코드",
        "TRDAR_CD_NM": "상권_코드_명",
        "SVC_INDUTY_CD": "서비스_업종_코드",
        "SVC_INDUTY_CD_NM": "서비스_업종_코드_명",
        "SIMILR_INDUTY_STOR_CO": "유사_업종_점포_수",
        "STOR_CO": "점포_수",
        "FRC_STOR_CO": "프랜차이즈_점포_수",
        "OPBIZ_RT": "개업_율",
        "OPBIZ_STOR_CO": "개업_점포_수",
        "CLSBIZ_RT": "폐업_률",
        "CLSBIZ_STOR_CO": "폐업_점포_수",
    },
    "area": {
        "TRDAR_SE_CD": "상권_구분_코드",
        "TRDAR_SE_CD_NM": "상권_구분_코드_명",
        "TRDAR_CD": "상권_코드",
        "TRDAR_CD_NM": "상권_코드_명",
        "XCNTS_VALUE": "엑스좌표_값",
        "YDNTS_VALUE": "와이좌표_값",
        "SIGNGU_CD": "자치구_코드",
        "SIGNGU_CD_NM": "자치구_코드_명",
        "ADSTRD_CD": "행정동_코드",
        "ADSTRD_CD_NM": "행정동_코드_명",
        "RELM_AR": "영역_면적",
    },
}


def _apply_api_aliases(df: pd.DataFrame, dataset_key: str, verbose: bool = True) -> pd.DataFrame:
    """Open API 영문 필드 코드를 한글 기대 컬럼명으로 직접 rename."""
    alias_map = API_COLUMN_ALIASES.get(dataset_key, {})
    direct_rename = {k: v for k, v in alias_map.items() if k in df.columns}
    if direct_rename:
        df = df.rename(columns=direct_rename)
        if verbose:
            for src, dst in direct_rename.items():
                print(f"  [API 매칭] '{src}'  ->  '{dst}'")

    # STDR_YYQU_CD(예: '20241')는 연도+분기가 합쳐진 코드이므로
    # 기준_년_코드(2024) / 기준_분기_코드(1) 로 분리한다.
    if "STDR_YYQU_CD" in df.columns:
        yyqu = df["STDR_YYQU_CD"].astype(str)
        df["기준_년_코드"] = pd.to_numeric(yyqu.str[:4], errors="coerce")
        df["기준_분기_코드"] = pd.to_numeric(yyqu.str[4:5], errors="coerce")
        df = df.drop(columns=["STDR_YYQU_CD"])
        if verbose:
            print("  [API 매칭] 'STDR_YYQU_CD'  ->  '기준_년_코드' + '기준_분기_코드' (분리)")

    # 서울 열린데이터광장에서 CSV를 직접 다운로드하면 헤더가 한글이며,
    # 연도+분기가 '기준_년분기_코드'(예: 20261) 한 컬럼으로 합쳐져 온다.
    # 병합 키(기준_년_코드/기준_분기_코드)로 쓰기 위해 분리한다.
    if "기준_년분기_코드" in df.columns and not (
        "기준_년_코드" in df.columns and "기준_분기_코드" in df.columns
    ):
        yq = df["기준_년분기_코드"].astype(str).str.split(".").str[0]
        df["기준_년_코드"] = pd.to_numeric(yq.str[:4], errors="coerce")
        df["기준_분기_코드"] = pd.to_numeric(yq.str[4:5], errors="coerce")
        df = df.drop(columns=["기준_년분기_코드"])
        if verbose:
            print("  [CSV 매칭] '기준_년분기_코드'  ->  '기준_년_코드' + '기준_분기_코드' (분리)")

    # 점포 데이터 CSV는 점포 수 컬럼이 '전체_점포_수'로 온다.
    # feature engineering이 기대하는 '점포_수'로 맞춘다. (difflib 오매칭 방지)
    if "전체_점포_수" in df.columns and "점포_수" not in df.columns:
        df = df.rename(columns={"전체_점포_수": "점포_수"})
        if verbose:
            print("  [CSV 매칭] '전체_점포_수'  ->  '점포_수'")

    return df


def standardize_columns(df: pd.DataFrame, dataset_key: str, verbose: bool = True) -> pd.DataFrame:
    """Open API 영문 필드 코드를 우선 매핑한 뒤, 남은 컬럼은 기대 컬럼명으로 자동 매칭 후 rename."""
    if df is None:
        return None
    if verbose:
        print(f"\n[{dataset_key}] 컬럼 자동 매칭 중...")
    df = _apply_api_aliases(df, dataset_key, verbose=verbose)
    mapping = build_column_mapping(EXPECTED_COLUMNS[dataset_key], df.columns, verbose=verbose)
    df = rename_with_mapping(df, mapping)
    return df


def _looks_numeric(col_name: str) -> bool:
    return any(kw in col_name for kw in NUMERIC_HINT_KEYWORDS)


def _clip_outliers_iqr(series: pd.Series, k: float = 3.0) -> pd.Series:
    """IQR 기반으로 극단치를 클리핑(제거가 아니라 완화)한다."""
    s = pd.to_numeric(series, errors="coerce")
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    if pd.isna(iqr) or iqr == 0:
        return s
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return s.clip(lower=max(lower, 0), upper=upper)


def clean_dataframe(df: pd.DataFrame, dataset_key: str, verbose: bool = True) -> pd.DataFrame:
    """
    공통 정리 로직:
    - 컬럼명 표준화
    - 중복 행 제거
    - 숫자형 컬럼 변환 + 결측치 0 처리
    - 문자열 컬럼 공백 제거
    - 이상치 클리핑 (매출/유동인구/점포수 등 극단치 완화)
    """
    if df is None:
        print(f"[{dataset_key}] 데이터가 없어 전처리를 건너뜁니다.")
        return None

    df = standardize_columns(df, dataset_key, verbose=verbose)

    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    if verbose and before != after:
        print(f"[{dataset_key}] 중복 행 {before - after}건 제거")

    for col in df.columns:
        if df[col].dtype == object:
            # 코드/명칭성 문자열 컬럼: 공백 제거
            if not _looks_numeric(col):
                df[col] = df[col].astype(str).str.strip()
            else:
                # 숫자인데 문자열로 들어온 경우 (쉼표 등 제거 후 변환)
                df[col] = (
                    df[col].astype(str)
                    .str.replace(",", "", regex=False)
                    .str.replace(" ", "", regex=False)
                )
                df[col] = pd.to_numeric(df[col], errors="coerce")

        if _looks_numeric(col) and pd.api.types.is_numeric_dtype(df[col]):
            df[col] = _clip_outliers_iqr(df[col])
            df[col] = df[col].fillna(0)

    # 기준_년_코드 / 기준_분기_코드는 정수형으로 통일 (병합 키 안정성을 위해)
    for key_col in ["기준_년_코드", "기준_분기_코드", "상권_코드"]:
        if key_col in df.columns:
            before_n = len(df)
            numeric_key = pd.to_numeric(df[key_col], errors="coerce")
            dropped = numeric_key.isna().sum()
            if before_n > 0 and dropped / before_n > 0.3:
                print(
                    f"  [경고] '{key_col}' 컬럼을 숫자로 변환하지 못한 행이 "
                    f"{dropped}/{before_n}건({dropped/before_n:.0%})입니다. "
                    f"원본 CSV에서 해당 컬럼이 숫자형 코드가 맞는지 확인해주세요."
                )
            df[key_col] = numeric_key
            df = df.dropna(subset=[key_col])
            df[key_col] = df[key_col].astype(int)

    if verbose:
        print(f"[{dataset_key}] 전처리 완료: shape={df.shape}")

    return df


def preprocess_all(data: dict, verbose: bool = True) -> dict:
    """data_loader.load_all_data() 결과 dict 전체를 전처리한다."""
    if verbose:
        print_section("전처리 시작")

    processed = {}
    for key, df in data.items():
        processed[key] = clean_dataframe(df, key, verbose=verbose)
    return processed
