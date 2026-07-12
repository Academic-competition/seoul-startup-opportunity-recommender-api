# -*- coding: utf-8 -*-
"""
utils.py
공통으로 사용하는 유틸리티 함수 모음
- 컬럼명 자동 매칭 (실제 CSV 컬럼명이 기대 컬럼명과 다를 수 있으므로)
- 안전한 나눗셈 / 정규화
- 인코딩 자동 감지 로직 보조
"""

import difflib
import numpy as np
import pandas as pd


# ------------------------------------------------------------------
# 컬럼 자동 매칭
# ------------------------------------------------------------------
def find_best_column(expected_name: str, actual_columns, cutoff: float = 0.6):
    """
    기대하는 컬럼명(expected_name)과 가장 유사한 실제 컬럼명을
    difflib을 이용해 자동으로 찾아준다.

    1) 완전히 동일한 이름이 있으면 그대로 반환
    2) 공백/언더바 제거 후 동일하면 반환
    3) 그래도 없으면 유사도 기반(difflib) 매칭
    4) 매칭 실패 시 None 반환
    """
    if expected_name in actual_columns:
        return expected_name

    def _norm(s):
        return str(s).replace(" ", "").replace("_", "").lower()

    norm_map = {_norm(c): c for c in actual_columns}
    norm_expected = _norm(expected_name)
    if norm_expected in norm_map:
        return norm_map[norm_expected]

    matches = difflib.get_close_matches(
        expected_name, list(actual_columns), n=1, cutoff=cutoff
    )
    if matches:
        return matches[0]

    # normalize 된 문자열 기준으로도 한번 더 시도
    norm_matches = difflib.get_close_matches(
        norm_expected, list(norm_map.keys()), n=1, cutoff=cutoff
    )
    if norm_matches:
        return norm_map[norm_matches[0]]

    return None


def build_column_mapping(expected_columns, actual_columns, verbose=True):
    """
    기대 컬럼 리스트 전체에 대해 실제 컬럼명을 자동으로 매칭한 딕셔너리를 반환.
    {기대_컬럼명: 실제_컬럼명 or None}
    매칭되지 않은 컬럼은 verbose=True일 때 경고 출력.
    """
    mapping = {}
    for col in expected_columns:
        matched = find_best_column(col, actual_columns)
        mapping[col] = matched
        if verbose and matched is None:
            print(f"  [경고] '{col}' 에 대응하는 컬럼을 찾지 못했습니다.")
        elif verbose and matched != col:
            print(f"  [매칭] '{col}'  ->  '{matched}'")
    return mapping


def rename_with_mapping(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """
    {기대_컬럼명: 실제_컬럼명} 매핑을 이용해
    실제 컬럼명을 기대_컬럼명으로 rename 한다. (매칭 안 된 항목은 무시)
    """
    rename_dict = {v: k for k, v in mapping.items() if v is not None and v in df.columns}
    return df.rename(columns=rename_dict)


# ------------------------------------------------------------------
# 안전 연산
# ------------------------------------------------------------------
def safe_divide(numerator, denominator, fill_value: float = 0.0):
    """
    0으로 나누기 / NaN / inf 문제를 안전하게 처리하는 나눗셈.
    numerator, denominator 는 pandas Series 혹은 숫자.
    """
    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")

    with np.errstate(divide="ignore", invalid="ignore"):
        result = numerator / denominator

    result = result.replace([np.inf, -np.inf], np.nan)
    result = result.fillna(fill_value)
    return result


def normalize_0_100(series: pd.Series, fill_value: float = 50.0) -> pd.Series:
    """
    Series를 0~100 범위로 min-max 정규화.
    모든 값이 동일하거나 데이터가 부족하면 fill_value로 채운다.
    """
    s = pd.to_numeric(series, errors="coerce")
    s_clean = s.replace([np.inf, -np.inf], np.nan)

    min_v = s_clean.min()
    max_v = s_clean.max()

    if pd.isna(min_v) or pd.isna(max_v) or max_v == min_v:
        return pd.Series([fill_value] * len(series), index=series.index)

    normalized = (s_clean - min_v) / (max_v - min_v) * 100
    normalized = normalized.fillna(fill_value)
    return normalized.clip(0, 100)


def clean_numeric_column(series: pd.Series, fill_value: float = 0.0) -> pd.Series:
    """숫자형 컬럼의 결측치, 무한대 값을 안전하게 처리."""
    s = pd.to_numeric(series, errors="coerce")
    s = s.replace([np.inf, -np.inf], np.nan)
    return s.fillna(fill_value)


# ------------------------------------------------------------------
# 출력 보조
# ------------------------------------------------------------------
def print_section(title: str):
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)


def print_columns(df: pd.DataFrame, name: str, n: int = 100):
    print(f"\n[{name}] shape={df.shape}")
    cols = list(df.columns)[:n]
    print(f"[{name}] columns ({len(df.columns)}개):")
    for c in cols:
        print(f"   - {c}")


# ------------------------------------------------------------------
# 좌표 변환 (서울시 상권분석서비스 좌표는 EPSG:5181 TM 좌표계인 경우가 많음)
# ------------------------------------------------------------------
def batch_tm_to_latlon(x_series: pd.Series, y_series: pd.Series):
    """
    좌표 배열 전체를 위경도(WGS84)로 변환.
    - x 값이 이미 경도(120~132) 범위로 보이면 변환하지 않고 그대로 사용.
    - pyproj 미설치/변환 실패 시 NaN Series 반환 (호출부에서 지도 시각화를 건너뛰도록 처리).
    """
    x_series = pd.to_numeric(x_series, errors="coerce")
    y_series = pd.to_numeric(y_series, errors="coerce")

    sample = x_series.dropna()
    if len(sample) > 0 and sample.between(120, 132).mean() > 0.8:
        return y_series, x_series  # 이미 위경도로 보임 (x=lon, y=lat)

    try:
        from pyproj import Transformer
        transformer = Transformer.from_crs("EPSG:5181", "EPSG:4326", always_xy=True)
        lon, lat = transformer.transform(x_series.values, y_series.values)
        return pd.Series(lat, index=x_series.index), pd.Series(lon, index=x_series.index)
    except Exception:
        nan_series = pd.Series([np.nan] * len(x_series), index=x_series.index)
        return nan_series, nan_series
