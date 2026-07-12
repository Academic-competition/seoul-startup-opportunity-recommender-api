# -*- coding: utf-8 -*-
"""
data_loader.py
서울시 상권분석서비스 4종 데이터를 로드하는 모듈

1) 추정매출 데이터        (sales)
2) 유동인구 데이터         (population)
3) 점포 데이터             (store)
4) 상권 영역(좌표) 데이터   (area)

- 파일 경로: data/raw/ 아래에 두는 것을 기본으로 한다.
- 인코딩: 공공데이터포털 CSV는 대부분 cp949/euc-kr 인 경우가 많아
  utf-8-sig -> cp949 -> euc-kr 순서로 자동 시도한다.
- 실제 컬럼명이 다를 수 있으므로 로드 직후 컬럼을 출력해서 확인할 수 있게 한다.
"""

import os
import pandas as pd

from utils import print_section, print_columns

# 프로젝트 루트 기준 데이터 경로
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

# 파일명은 필요 시 이 부분만 바꾸면 된다.
FILE_NAMES = {
    "sales": "sales.csv",          # 추정매출 데이터
    "population": "population.csv",  # 유동인구 데이터
    "store": "store.csv",          # 점포 데이터
    "area": "area.csv",            # 상권 영역 데이터
}

ENCODING_CANDIDATES = ["utf-8-sig", "utf-8", "cp949", "euc-kr"]


def _read_csv_safely(filepath: str) -> pd.DataFrame:
    """여러 인코딩을 순서대로 시도해서 CSV를 읽는다."""
    last_error = None
    for enc in ENCODING_CANDIDATES:
        try:
            df = pd.read_csv(filepath, encoding=enc, low_memory=False)
            print(f"  -> 인코딩 '{enc}' 로 로드 성공: {os.path.basename(filepath)}")
            return df
        except (UnicodeDecodeError, UnicodeError) as e:
            last_error = e
            continue
        except Exception as e:
            # 구분자 문제 등 인코딩 이외의 문제일 수도 있으므로 sep 옵션도 한번 시도
            try:
                df = pd.read_csv(filepath, encoding=enc, sep=None, engine="python", low_memory=False)
                print(f"  -> 인코딩 '{enc}' (자동 구분자) 로 로드 성공: {os.path.basename(filepath)}")
                return df
            except Exception as e2:
                last_error = e2
                continue
    raise IOError(f"'{filepath}' 파일을 어떤 인코딩으로도 읽지 못했습니다. 마지막 오류: {last_error}")


def load_single_csv(key: str, custom_path: str = None, verbose: bool = True) -> pd.DataFrame:
    """
    key: 'sales' | 'population' | 'store' | 'area'
    custom_path: 지정 시 FILE_NAMES 대신 해당 경로 사용
    """
    filepath = custom_path or os.path.join(RAW_DIR, FILE_NAMES[key])

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"[{key}] 데이터 파일을 찾을 수 없습니다: {filepath}\n"
            f"  -> data/raw/ 폴더에 '{FILE_NAMES[key]}' 파일을 넣어주세요. "
            f"(또는 load_single_csv(key, custom_path='실제경로')로 직접 지정 가능)"
        )

    df = _read_csv_safely(filepath)

    if verbose:
        print_columns(df, name=key)

    return df


def load_all_data(paths: dict = None, verbose: bool = True):
    """
    4개 데이터셋을 모두 로드한다.
    paths: {'sales': '경로', 'population': '경로', ...} 형태로 커스텀 경로를 줄 수 있음.
    반환: dict {'sales': df, 'population': df, 'store': df, 'area': df}
    """
    paths = paths or {}
    if verbose:
        print_section("데이터 로드 시작")

    data = {}
    missing = []
    for key in FILE_NAMES.keys():
        try:
            data[key] = load_single_csv(key, custom_path=paths.get(key), verbose=verbose)
        except FileNotFoundError as e:
            print(f"[경고] {e}")
            missing.append(key)
            data[key] = None

    if missing:
        print(
            f"\n[안내] 다음 데이터가 없어 일부 기능이 제한될 수 있습니다: {missing}\n"
            f"  data/raw/ 폴더에 파일을 넣거나 경로를 직접 지정해주세요."
        )

    return data


if __name__ == "__main__":
    # 단독 실행 시: 컬럼 확인용
    load_all_data()
