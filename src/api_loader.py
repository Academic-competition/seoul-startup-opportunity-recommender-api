# -*- coding: utf-8 -*-
"""
api_loader.py
서울 열린데이터광장 Open API(REST)를 호출해서 4개 데이터셋을 가져오는 모듈.

요청 형식: http://openapi.seoul.go.kr:8088/{키}/json/{서비스명}/{시작행}/{종료행}/
- 한 번에 최대 1,000건까지만 반환되므로, list_total_count를 보고 자동으로
  페이지네이션(반복 호출)해서 전체 데이터를 모은다.
- 응답의 RESULT.CODE가 'INFO-000'이 아니면 API 자체 오류 메시지를 그대로 출력한다.
  (예: 인증키 오류, 서비스명 오류, 요청 범위 초과 등)

사용 전 준비물: config.py 의 SEOUL_API_KEY, SERVICE_NAMES 를 채워야 한다.
"""

import os
import sys
import time
import requests
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import SEOUL_API_KEY, SERVICE_NAMES, BASE_URL, PAGE_SIZE, QUARTERS_TO_FETCH  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")

# api_loader 로 받아온 데이터를 어떤 파일명으로 저장할지 (data_loader.py의 FILE_NAMES와 동일해야 함)
OUTPUT_FILE_NAMES = {
    "sales": "sales.csv",
    "population": "population.csv",
    "store": "store.csv",
    "area": "area.csv",
}

# 알려진 API 오류 코드에 대한 안내 메시지
KNOWN_ERROR_HINTS = {
    "INFO-100": "인증키가 유효하지 않습니다. config.py의 SEOUL_API_KEY를 확인해주세요.",
    "INFO-200": "해당 조건에 맞는 데이터가 없습니다.",
    "INFO-300": "필수 값이 누락되었습니다. (서비스명 등)",
    "ERROR-336": "일별 트래픽 제한을 초과했습니다. 잠시 후 다시 시도해주세요.",
    "ERROR-337": "일별 트래픽 제한(과다호출) 오류입니다.",
    "ERROR-500": "서버 내부 오류입니다. 잠시 후 다시 시도해주세요.",
    "ERROR-600": "데이터베이스 연결 오류입니다.",
    "ERROR-601": "SQL 문 오류입니다. (서비스명이 잘못되었을 가능성이 높습니다)",
}


class SeoulAPIError(Exception):
    pass


def _request_page(service_name: str, start: int, end: int, extra_params=None, retries: int = 3):
    """단일 페이지(start~end 행)를 요청. extra_params가 있으면 URL 끝에 추가(예: 기준_년분기_코드). 실패 시 재시도."""
    extra_path = "/".join(str(p) for p in extra_params) if extra_params else ""
    url = f"{BASE_URL}/{SEOUL_API_KEY}/json/{service_name}/{start}/{end}/"
    if extra_path:
        url += f"{extra_path}/"

    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            return data
        except requests.exceptions.RequestException as e:
            last_exc = e
            print(f"  [재시도 {attempt}/{retries}] 요청 실패: {e}")
            time.sleep(1.5 * attempt)
        except ValueError as e:  # JSON 파싱 실패
            last_exc = e
            print(f"  [재시도 {attempt}/{retries}] JSON 파싱 실패: {e}")
            time.sleep(1.5 * attempt)

    raise SeoulAPIError(f"'{service_name}' 요청이 {retries}회 모두 실패했습니다: {last_exc}")


def fetch_all_rows(service_name: str, extra_params=None, verbose: bool = True) -> pd.DataFrame:
    """
    서비스명 하나에 대해 전체 데이터를 페이지네이션으로 모두 가져와 DataFrame으로 반환.
    extra_params: URL 끝에 붙일 추가 경로 파라미터 리스트 (예: ['20241'] -> 2024년 1분기만 조회)
    """
    if not service_name:
        raise ValueError(
            "서비스명이 비어있습니다. config.py 의 SERVICE_NAMES 딕셔너리를 먼저 채워주세요."
        )

    all_rows = []
    start = 1
    total_count = None

    while True:
        end = start + PAGE_SIZE - 1
        data = _request_page(service_name, start, end, extra_params=extra_params)

        # 최상위 키는 보통 서비스명과 동일하다.
        if service_name not in data:
            # 서비스명이 잘못되었거나 오류 응답 포맷일 수 있음
            raise SeoulAPIError(
                f"응답에서 '{service_name}' 키를 찾을 수 없습니다. "
                f"서비스명이 정확한지 확인해주세요. 응답 원본: {str(data)[:300]}"
            )

        payload = data[service_name]
        result = payload.get("RESULT", {})
        code = result.get("CODE", "")
        message = result.get("MESSAGE", "")

        if code == "INFO-200":
            # 해당 조건(분기 등)에 데이터가 없는 정상 케이스 -> 빈 DataFrame 반환
            if verbose:
                print(f"  [{service_name}] 조건에 맞는 데이터 없음 (params={extra_params})")
            return pd.DataFrame()

        if code and code != "INFO-000":
            hint = KNOWN_ERROR_HINTS.get(code, "")
            raise SeoulAPIError(f"API 오류 [{code}] {message} {('- ' + hint) if hint else ''}")

        rows = payload.get("row", [])
        all_rows.extend(rows)

        if total_count is None:
            total_count = payload.get("list_total_count", len(rows))
            if verbose:
                print(f"  [{service_name}] 전체 {total_count}건 확인, 페이지네이션 시작")

        if verbose:
            print(f"  [{service_name}] {start}~{end} 행 수신 ({len(rows)}건) - 누적 {len(all_rows)}/{total_count}")

        if len(all_rows) >= total_count or len(rows) == 0:
            break

        start = end + 1
        time.sleep(0.2)  # 과다 호출 방지용 짧은 대기

    df = pd.DataFrame(all_rows)
    if verbose:
        print(f"  [{service_name}] 최종 {len(df)}건, {len(df.columns)}개 컬럼 수신 완료")
    return df


def fetch_all_rows_by_quarters(service_name: str, quarters=None, verbose: bool = True) -> pd.DataFrame:
    """
    기준_년분기_코드 필터를 분기별로 반복 적용해서 전체 기간 데이터를 모두 모은다.
    quarters가 None이면 config.QUARTERS_TO_FETCH 를 사용.
    """
    quarters = quarters or QUARTERS_TO_FETCH
    frames = []
    for q in quarters:
        if verbose:
            print(f"\n  --- 분기 {q} 수집 중 ---")
        df_q = fetch_all_rows(service_name, extra_params=[q], verbose=verbose)
        if df_q is not None and len(df_q) > 0:
            frames.append(df_q)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


# 분기(기준_년분기_코드) 필터를 적용할 데이터셋. area(상권 영역)는 분기 구분이 없어 제외.
QUARTERLY_DATASETS = {"sales", "population", "store"}


def fetch_dataset(key: str, verbose: bool = True) -> pd.DataFrame:
    """key: 'sales' | 'population' | 'store' | 'area'"""
    service_name = SERVICE_NAMES.get(key, "")
    if verbose:
        print(f"\n[{key}] 서비스명 '{service_name}' 로 API 호출 시작")

    if key in QUARTERLY_DATASETS:
        return fetch_all_rows_by_quarters(service_name, verbose=verbose)
    return fetch_all_rows(service_name, verbose=verbose)


def fetch_all_datasets_and_save(save_csv: bool = True, verbose: bool = True) -> dict:
    """4개 데이터셋을 모두 API로 받아온 뒤, data/raw/*.csv 로 저장한다."""
    os.makedirs(RAW_DIR, exist_ok=True)
    results = {}

    for key in OUTPUT_FILE_NAMES.keys():
        try:
            df = fetch_dataset(key, verbose=verbose)
            results[key] = df

            if save_csv:
                out_path = os.path.join(RAW_DIR, OUTPUT_FILE_NAMES[key])
                df.to_csv(out_path, index=False, encoding="utf-8-sig")
                if verbose:
                    print(f"  -> 저장 완료: {out_path}")

        except (SeoulAPIError, ValueError) as e:
            print(f"[오류] '{key}' 데이터를 가져오지 못했습니다: {e}")
            results[key] = None

    return results


if __name__ == "__main__":
    missing = [k for k, v in SERVICE_NAMES.items() if not v]
    if missing:
        print(
            "config.py 의 SERVICE_NAMES 에서 다음 항목이 비어있습니다: "
            f"{missing}\n각 데이터셋 페이지의 [Open API] 탭에서 서비스명을 확인해 채워주세요."
        )
    else:
        fetch_all_datasets_and_save()
