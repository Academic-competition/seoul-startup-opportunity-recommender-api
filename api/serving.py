# -*- coding: utf-8 -*-
"""
serving.py — 웹 데모(sanggwon-web) 연동용 서빙 데이터 빌드

train_model.py가 만든 회귀 모델(models/sales_model.pkl)과 원본 4종 데이터를
읽어, 상권×업종 단위 서빙 테이블을 메모리에 구성한다. FastAPI 서버(api/server.py)는
이 구조에서 O(1) 조회로 /predict, /meta/* 를 응답한다.

프론트(웹 데모)의 내부 계약은 lib/contracts.ts, 이 서버가 채워야 하는 외부 계약은
lib/normalize.ts(analyzeViaModel / metaViaModel)에 정의되어 있다. 여기서는 그 외부
계약(raw) 형태로 응답을 만든다. 신호등 grade·면책문구·집계수준 배지는 웹 라우트가
강제 주입하므로 여기서는 넣지 않는다(생존 확률·매출 추정치 등 '원천 수치'만 제공).
"""

from __future__ import annotations

import gzip
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# src/ 모듈 (프로젝트 원본 파이프라인 재사용)
from data_loader import load_all_data           # noqa: E402
from preprocess import preprocess_all           # noqa: E402
from feature_engineering import build_feature_table  # noqa: E402
from train_model import load_model              # noqa: E402
from recommend import predict_sales, get_latest_snapshot  # noqa: E402
from utils import batch_tm_to_latlon            # noqa: E402

EXPORTS_DIR = os.path.join(BASE_DIR, "exports")

REVENUE_HORIZON_BASIS = "empirical_closure_rate"
# 폐업률은 상권×업종 표본이 얇으면 0으로 튀므로, 생존율은 '업종 단위(서울 전체)'
# 평균 폐업률로 산출한다(상권별 동일). 웹 데모 README의 정직성 설계와 일치.
SURVIVAL_GRANULARITY = "seoul_industry"
COMPETITION_GRANULARITY = "sangwon_industry"

AGE_BANDS = [
    ("연령대_10_유동인구_수", "10s"),
    ("연령대_20_유동인구_수", "20s"),
    ("연령대_30_유동인구_수", "30s"),
    ("연령대_40_유동인구_수", "40s"),
    ("연령대_50_유동인구_수", "50s"),
    ("연령대_60_이상_유동인구_수", "60s+"),
]

# ---- 상세 분석용 컬럼 매핑 (golmok 벤치마크 확장 — 보유 CSV의 미사용 컬럼 활용) ----
DAY_LABELS = ["월", "화", "수", "목", "금", "토", "일"]
SALES_DAY_COLS = [f"{d}요일_매출_금액" for d in DAY_LABELS]
POP_DAY_COLS = [f"{d}요일_유동인구_수" for d in DAY_LABELS]

TIME_LABELS = ["00~06", "06~11", "11~14", "14~17", "17~21", "21~24"]
SALES_TIME_COLS = [f"시간대_{t}_매출_금액" for t in TIME_LABELS]
POP_TIME_COLS = [f"시간대_{t.replace('~', '_')}_유동인구_수" for t in TIME_LABELS]

GENDER_LABELS = ["남성", "여성"]
SALES_GENDER_COLS = [f"{g}_매출_금액" for g in GENDER_LABELS]
POP_GENDER_COLS = [f"{g}_유동인구_수" for g in GENDER_LABELS]

AGE_SALES_BANDS = [
    ("연령대_10_매출_금액", "10s"),
    ("연령대_20_매출_금액", "20s"),
    ("연령대_30_매출_금액", "30s"),
    ("연령대_40_매출_금액", "40s"),
    ("연령대_50_매출_금액", "50s"),
    ("연령대_60_이상_매출_금액", "60s+"),
]

FOOT_TREND_MAX_QUARTERS = 8  # 유동인구는 21분기 보유 — payload 크기 위해 최근 N개만


def _ratio_slices(rec, cols, labels) -> list | None:
    """컬럼 묶음 → [{label, ratio}] (그룹 합 대비 비중). 합이 0이거나 컬럼 없으면 None."""
    vals = [(_f(rec.get(c)) or 0.0) for c in cols]
    total = sum(vals)
    if total <= 0:
        return None
    return [{"label": lb, "ratio": round(v / total, 4)} for lb, v in zip(labels, vals)]


# ---- 치안 참고 (자치구 5대 범죄) ------------------------------------
# 데이터: 서울 열린데이터광장 '서울시 5대 범죄 발생현황 통계'(자치구별) CSV를
# data/raw/crime.csv 로 두면 로드된다. 없으면 None → 웹이 '예시 데이터' 배지로 폴백.
# 인구 보정(선택): data/raw/gu_population.csv (자치구·인구 컬럼) 있으면 10만명당 발생률 계산.
CRIME_CSV = os.path.join(BASE_DIR, "data", "raw", "crime.csv")
GU_POP_CSV = os.path.join(BASE_DIR, "data", "raw", "gu_population.csv")
CRIME_TYPES = [("살인", "살인"), ("강도", "강도"), ("강간", "성범죄"), ("절도", "절도"), ("폭력", "폭력")]


def _read_csv_any_encoding(path: str, **kwargs):
    for enc in ["utf-8-sig", "utf-8", "cp949", "euc-kr"]:
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return None


def _load_gu_population(known_gus: set) -> dict:
    """
    자치구별 주민등록인구 파싱 (열린데이터광장 통계 CSV — 멀티행 헤더 대응).
    형태 예: 헤더 2행(자치구별(1)/성별(1)/합계/0세...), 데이터 행(구명, 합계|남자|여자, 총인구, ...).
    반환: {구명: 총인구}. 실패 시 빈 dict (per100k만 생략됨).
    """
    if not os.path.exists(GU_POP_CSV):
        return {}
    try:
        df = _read_csv_any_encoding(GU_POP_CSV, header=None, low_memory=False)
        if df is None or df.empty:
            return {}
        # 데이터 시작 행 = 어떤 셀이든 자치구명이 처음 등장하는 행
        first_data = None
        gu_col = None
        for i in range(min(8, len(df))):
            row = [str(v).strip() for v in df.iloc[i].tolist()]
            hit = next((j for j, v in enumerate(row) if v in known_gus), None)
            if hit is not None:
                first_data, gu_col = i, hit
                break
        if first_data is None:
            return {}
        header = df.iloc[:first_data].fillna("").astype(str)
        labels = [" ".join(header[c].tolist()).strip() for c in df.columns]
        body = df.iloc[first_data:].reset_index(drop=True)

        # 성별/구분 컬럼(합계·남자·여자 값)이 있으면 '합계' 행만 사용
        sex_col = None
        for j in range(len(df.columns)):
            vals = set(str(v).strip() for v in body[j].dropna().tolist()[:60])
            if j != gu_col and vals and vals <= {"합계", "남자", "여자", "계", "남", "여", "nan", ""}:
                sex_col = j
                break

        # 인구 컬럼 = 헤더 라벨에 '합계'/'인구'/'계'가 들어간 첫 수치 열 (구/성별 열 제외)
        pop_col = None
        for j, lb in enumerate(labels):
            if j in (gu_col, sex_col):
                continue
            if ("합계" in lb) or ("인구" in lb) or lb.endswith("계"):
                pop_col = j
                break
        if pop_col is None:
            pop_col = next((j for j in range(len(df.columns)) if j not in (gu_col, sex_col)), None)
        if pop_col is None:
            return {}

        out: dict = {}
        for r in body.to_dict("records"):
            gu = str(r.get(gu_col, "")).strip()
            if gu not in known_gus:
                continue
            if sex_col is not None and str(r.get(sex_col, "")).strip() not in ("합계", "계"):
                continue
            v = _f(str(r.get(pop_col, "")).replace(",", ""))
            if v and v > 10_000:  # 자치구 인구 하한 방어
                out[gu] = v
        return out
    except Exception as e:
        print(f"  [치안] gu_population.csv 파싱 실패(인구 보정 생략): {e}")
        return {}


def _load_crime_stats(known_gus: set, verbose: bool = True) -> dict | None:
    """
    자치구별 5대 범죄 '발생' 건수를 방어적으로 파싱한다.
    통계 CSV는 배포본마다 헤더가 달라(멀티행 헤더/죄종별 발생·검거 열) 키워드로 찾는다.
    실패하면 None (파이프라인은 죽지 않고 웹이 예시 데이터로 폴백).
    """
    if not os.path.exists(CRIME_CSV):
        return None
    try:
        # 멀티행 헤더 대응: 우선 헤더 2행을 합쳐 보고, 자치구 값이 나오는 형태를 고른다.
        df = _read_csv_any_encoding(CRIME_CSV, header=None, low_memory=False)
        if df is None or df.empty:
            return None

        # 헤더 행 수 추정: '자치구' 텍스트가 들어있는 첫 행까지를 헤더로 본다 (최대 3행)
        header_rows = 1
        for i in range(min(3, len(df))):
            row_text = " ".join(str(v) for v in df.iloc[i].tolist())
            if "자치구" in row_text or "구분" in row_text:
                header_rows = i + 1
        header = df.iloc[:header_rows].fillna("").astype(str)
        cols = [" ".join(header[c].tolist()).strip() for c in df.columns]
        body = df.iloc[header_rows:].reset_index(drop=True)
        body.columns = cols

        # 자치구 컬럼: 값에 known_gus(강남구 등)가 다수 등장하는 첫 컬럼
        gu_col = None
        for c in body.columns:
            vals = body[c].astype(str).str.strip()
            if (vals.isin(known_gus)).sum() >= 10:
                gu_col = c
                break
        if gu_col is None:
            return None

        # 연도 컬럼(있으면 최신 연도만)
        year = None
        year_col = next((c for c in body.columns if ("기간" in c or "년" in c or "시점" in c)), None)
        if year_col is not None:
            yr = pd.to_numeric(body[year_col].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
            if yr.notna().any():
                year = int(yr.max())
                body = body[yr == year]

        # 죄종별 '발생' 컬럼 (발생/검거 열이 나뉘면 발생 우선, 없으면 죄종명 단독 컬럼)
        def _find_col(keyword: str):
            cands = [c for c in body.columns if keyword in c]
            occur = [c for c in cands if "발생" in c]
            pick = occur or [c for c in cands if "검거" not in c]
            return pick[0] if pick else None

        type_cols = {label: _find_col(kw) for kw, label in CRIME_TYPES}
        if not any(type_cols.values()):
            return None

        by_gu: dict = {}
        for r in body.to_dict("records"):
            gu = str(r.get(gu_col, "")).strip()
            if gu not in known_gus:
                continue
            by_type = []
            total = 0.0
            for kw, label in CRIME_TYPES:
                col = type_cols.get(label)
                v = _f(str(r.get(col, "")).replace(",", "")) if col else None
                if v is not None:
                    by_type.append({"label": label, "count": int(round(v))})
                    total += v
            if by_type:
                by_gu[gu] = {"total": int(round(total)), "byType": by_type}
        if len(by_gu) < 10:
            return None

        # 인구 보정 (선택 파일)
        pop_by_gu = _load_gu_population(known_gus)

        totals = sorted((v["total"] for v in by_gu.values()))
        seoul_avg = sum(totals) / len(totals) if totals else None
        # 발생 건수 적은 순 순위 (1 = 가장 적음)
        ranks = {gu: 1 + sum(1 for t in totals if t < v["total"]) for gu, v in by_gu.items()}

        if verbose:
            print(f"  [치안] crime.csv 로드: {len(by_gu)}개 자치구, 기준연도 {year}, "
                  f"인구보정 {'O' if pop_by_gu else 'X'}")
        return {
            "year": str(year) if year else "unknown",
            "byGu": by_gu,
            "rankByGu": ranks,
            "guCount": len(by_gu),
            "seoulAvgTotal": seoul_avg,
            "popByGu": pop_by_gu,
        }
    except Exception as e:  # 통계 CSV 포맷 편차 방어 — 실패해도 서빙은 계속
        print(f"  [치안] crime.csv 파싱 실패(예시 데이터 폴백): {e}")
        return None


def _build_detail_sources(raw: dict, gu_by_sangwon: dict) -> dict:
    """
    상세 분석 소스를 '클리핑 전 원본(raw CSV)'에서 구축한다.

    학습 파이프라인(preprocess)은 IQR 클리핑으로 극단치를 완화하는데, 이는 모델에는
    적절하지만 추이·증감·비교 지표에서는 상위 상권 값이 상한에 고정되어 분기 변화가
    지워진다. 그래서 리포트 상세 지표는 원본 값으로 계산한다(정직성).
    """
    out = {
        "hist_by_key": {},          # (상권,업종) → [{yq, sales, stores, open, close}]
        "foot_hist_by_sangwon": {},  # 상권 → [{yq, foot}]
        "sales_latest": {},          # (상권,업종) → 최신 분기 sales 원본 row
        "store_latest": {},          # (상권,업종) → 최신 분기 store 원본 row
        "pop_latest": {},            # 상권 → 최신 분기 population 원본 row
        "agg_seoul": {},             # 업종 → {stores, sales} (최신 분기, 원본 합)
        "agg_gu": {},                # (구,업종) → {stores, sales}
    }
    sales = raw.get("sales")
    store = raw.get("store")
    pop = raw.get("population")

    def _prep(df, need_industry: bool):
        if df is None or "기준_년분기_코드" not in df.columns:
            return None
        d = df.copy()
        d["_yq"] = pd.to_numeric(d["기준_년분기_코드"], errors="coerce")
        d["_sc"] = pd.to_numeric(d.get("상권_코드"), errors="coerce")
        d = d.dropna(subset=["_yq", "_sc"])
        d["_yq"] = d["_yq"].astype(int)
        d["_sc"] = d["_sc"].astype(int)
        if need_industry:
            if "서비스_업종_코드" not in d.columns:
                return None
            d["_ic"] = d["서비스_업종_코드"].astype(str)
        return d

    s = _prep(sales, need_industry=True)
    st = _prep(store, need_industry=True)
    p = _prep(pop, need_industry=False)

    # ---- 분기 이력 (sales + store를 yq 기준으로 결합) ----
    sales_hist: dict = {}
    if s is not None:
        s["_amt"] = pd.to_numeric(s["당월_매출_금액"], errors="coerce")
        for (sc, ic), sub in s.groupby(["_sc", "_ic"]):
            sales_hist[(int(sc), str(ic))] = {
                int(r["_yq"]): _f(r["_amt"]) for r in sub.to_dict("records")
            }
    store_hist: dict = {}
    if st is not None:
        stores_col = "전체_점포_수" if "전체_점포_수" in st.columns else "점포_수"
        for c in [stores_col, "개업_점포_수", "폐업_점포_수"]:
            if c in st.columns:
                st[c] = pd.to_numeric(st[c], errors="coerce")
        for (sc, ic), sub in st.groupby(["_sc", "_ic"]):
            store_hist[(int(sc), str(ic))] = {
                int(r["_yq"]): {
                    "stores": _f(r.get(stores_col)),
                    "open": _f(r.get("개업_점포_수")),
                    "close": _f(r.get("폐업_점포_수")),
                }
                for r in sub.to_dict("records")
            }
    for key in set(sales_hist) | set(store_hist):
        yqs = sorted(set(sales_hist.get(key, {})) | set(store_hist.get(key, {})))
        rows = []
        for yq in yqs:
            strow = store_hist.get(key, {}).get(yq, {})
            rows.append({
                "yq": yq,
                "sales": sales_hist.get(key, {}).get(yq),
                "stores": strow.get("stores"),
                "open": strow.get("open"),
                "close": strow.get("close"),
            })
        out["hist_by_key"][key] = rows

    # ---- 유동인구 이력 (상권 단위 — 21분기) ----
    if p is not None and "총_유동인구_수" in p.columns:
        p["_foot"] = pd.to_numeric(p["총_유동인구_수"], errors="coerce")
        for sc, sub in p.groupby("_sc"):
            sub = sub.sort_values("_yq")
            out["foot_hist_by_sangwon"][int(sc)] = [
                {"yq": int(r["_yq"]), "foot": _f(r["_foot"])} for r in sub.to_dict("records")
            ]

    # ---- 최신 분기 원본 row (비율·개폐업·프랜차이즈용) ----
    if s is not None and len(s):
        latest_yq = int(s["_yq"].max())
        for r in s[s["_yq"] == latest_yq].to_dict("records"):
            out["sales_latest"][(int(r["_sc"]), str(r["_ic"]))] = r
    if st is not None and len(st):
        latest_yq = int(st["_yq"].max())
        for r in st[st["_yq"] == latest_yq].to_dict("records"):
            out["store_latest"][(int(r["_sc"]), str(r["_ic"]))] = r
    if p is not None and len(p):
        latest_yq = int(p["_yq"].max())
        for r in p[p["_yq"] == latest_yq].to_dict("records"):
            out["pop_latest"][int(r["_sc"])] = r

    # ---- 3단 비교 집계 (최신 분기, 원본 값 합) ----
    stores_key = "전체_점포_수" if (st is not None and "전체_점포_수" in st.columns) else "점포_수"
    for (sc, ic), srow in out["store_latest"].items():
        stores = _f(srow.get(stores_key)) or 0.0
        srec = out["sales_latest"].get((sc, ic))
        amt = _f(srec.get("당월_매출_금액")) if srec else None
        seoul = out["agg_seoul"].setdefault(ic, {"stores": 0.0, "sales": 0.0})
        seoul["stores"] += stores
        seoul["sales"] += amt or 0.0
        gu_name = gu_by_sangwon.get(sc)
        if gu_name:
            gu = out["agg_gu"].setdefault((str(gu_name), ic), {"stores": 0.0, "sales": 0.0})
            gu["stores"] += stores
            gu["sales"] += amt or 0.0
    return out


# ------------------------------------------------------------------
# 유틸
# ------------------------------------------------------------------
def _f(v):
    """numpy/NaN 안전 → JSON 직렬화 가능한 float 또는 None."""
    try:
        if v is None:
            return None
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _i(v):
    f = _f(v)
    return int(round(f)) if f is not None else None


def _quarter_label(year: int, q: int) -> str:
    return f"{int(year)}-Q{int(q)}"


def survival_from_closure(closure_rate_pct: float) -> float:
    """
    분기 폐업률(%) → 3년(12분기) 생존확률로 환산.
    실측 폐업률의 단순 환산치이며 예측이 아니다(basis=empirical_closure_rate).
    """
    r = _f(closure_rate_pct)
    if r is None:
        return 0.5
    q = min(max(r / 100.0, 0.0), 0.5)
    s = (1.0 - q) ** 12
    return round(min(max(s, 0.05), 0.99), 4)


def _confidence(store_count) -> str:
    n = _f(store_count) or 0
    if n >= 30:
        return "high"
    if n >= 5:
        return "medium"
    return "low"


# ------------------------------------------------------------------
# 서빙 데이터
# ------------------------------------------------------------------
class ServingData:
    def __init__(self, snap: pd.DataFrame, sangwon_meta: dict,
                 industries: list, survival_by_industry: dict,
                 data_as_of: str, model_name: str,
                 detail_sources: dict | None = None):
        self.snap = snap
        self.sangwon_meta = sangwon_meta          # {상권_코드(int): {...}}
        self.industries = industries              # [{code, name}]
        self.survival_by_industry = survival_by_industry  # {업종코드: prob}
        self.data_as_of = data_as_of
        self.model_name = model_name
        # 상세 분석 소스 (클리핑 전 원본 기반 — _build_detail_sources 참조)
        d = detail_sources or {}
        self.hist_by_key = d.get("hist_by_key", {})
        self.foot_hist_by_sangwon = d.get("foot_hist_by_sangwon", {})
        self.sales_latest = d.get("sales_latest", {})
        self.store_latest = d.get("store_latest", {})
        self.pop_latest = d.get("pop_latest", {})
        self.agg_seoul = d.get("agg_seoul", {})
        self.agg_gu = d.get("agg_gu", {})
        self.crime_stats = d.get("crime_stats")  # None이면 웹이 '예시 데이터'로 폴백
        if self.crime_stats:
            self.sources.append("서울 열린데이터광장 — 서울시 5대 범죄 발생현황 (자치구, 경찰청)")
        self.sources = [
            "서울 열린데이터광장 상권분석서비스 — 추정매출-상권",
            "서울 열린데이터광장 상권분석서비스 — 길단위인구-상권",
            "서울 열린데이터광장 상권분석서비스 — 점포-상권",
            "서울 열린데이터광장 상권분석서비스 — 영역-상권",
        ]
        # (상권_코드, 업종코드) → row dict 조회용
        self._lookup = {}
        for rec in snap.to_dict("records"):
            key = (_i(rec.get("상권_코드")), str(rec.get("서비스_업종_코드")))
            self._lookup[key] = rec

    # ---- meta ----
    def meta_industries(self) -> dict:
        return {"dataAsOf": self.data_as_of, "industries": self.industries}

    def meta_sangwons(self) -> dict:
        sangwons = []
        for code, m in self.sangwon_meta.items():
            sangwons.append({
                "code": code,
                "name": m.get("name"),
                "category": m.get("category"),
                "gu": m.get("gu"),
                "dong": m.get("dong"),
                "lat": m.get("lat"),
                "lon": m.get("lon"),
            })
        sangwons.sort(key=lambda s: (s["gu"] or "", s["name"] or ""))
        return {"dataAsOf": self.data_as_of, "sangwons": sangwons}

    # ---- predict ----
    def predict(self, sangwon_code: int, industry_code: str) -> dict:
        sango = self.sangwon_meta.get(int(sangwon_code), {})
        ind_name = next((i["name"] for i in self.industries if i["code"] == industry_code), None)

        sangwon_obj = {
            "code": int(sangwon_code),
            "name": sango.get("name"),
            "gu": sango.get("gu"),
            "dong": sango.get("dong"),
            "lat": sango.get("lat"),
            "lon": sango.get("lon"),
        }
        industry_obj = {"code": str(industry_code), "name": ind_name}

        rec = self._lookup.get((int(sangwon_code), str(industry_code)))
        if rec is None:
            # 표본 없음(UC-004): 해당 상권×업종 조합의 매출 데이터가 없음
            return {
                "status": "insufficient_data",
                "sangwon": sangwon_obj,
                "industry": industry_obj,
                "survival": None, "revenue": None, "context": None, "narrative": None,
                "meta": {
                    "confidence": "low", "sampleSize": 0,
                    "dataAsOf": self.data_as_of, "sources": self.sources,
                },
            }

        # 점포수·프랜차이즈는 노출 지표이므로 클리핑 전 원본(raw) 우선 (학습 피처와 분리)
        strow = self.store_latest.get((int(sangwon_code), str(industry_code))) or {}
        _stores_col = "전체_점포_수" if "전체_점포_수" in strow else "점포_수"
        _raw_stores = _f(strow.get(_stores_col))
        store_count = _raw_stores if _raw_stores is not None else (_f(rec.get("점포_수")) or 0)
        total_pop = _f(rec.get("총_유동인구_수"))
        franchise = _f(strow.get("프랜차이즈_점포_수"))
        if franchise is None:
            franchise = _f(rec.get("프랜차이즈_점포_수"))
        franchise_ratio = round(franchise / store_count, 4) if (franchise is not None and store_count) else None

        survival_prob = self.survival_by_industry.get(str(industry_code))

        demographics = []
        for col, band in AGE_BANDS:
            val = _f(rec.get(col))
            ratio = round(val / total_pop, 4) if (val is not None and total_pop) else 0.0
            demographics.append({"ageBand": band, "ratio": ratio})

        result = {
            "status": "ok",
            "sangwon": sangwon_obj,
            "industry": industry_obj,
            "survival": {
                "probability": survival_prob,
                "horizonYears": 3,
                "basis": REVENUE_HORIZON_BASIS,
                "granularity": SURVIVAL_GRANULARITY,
            } if survival_prob is not None else None,
            "revenue": {
                "monthlyEstimateKRW": _i(rec.get("예상_매출")) or 0,
                "percentileAmongSangwons": round(_f(rec.get("예상매출_백분위")), 1)
                if _f(rec.get("예상매출_백분위")) is not None else None,
            },
            "context": {
                "footTraffic": {
                    "total": _i(total_pop) or 0,
                    "friday": _i(rec.get("금요일_유동인구_수")),
                    "saturday": _i(rec.get("토요일_유동인구_수")),
                },
                "competition": {
                    "storeCount": _i(store_count),
                    "franchiseRatio": franchise_ratio,
                    "granularity": COMPETITION_GRANULARITY,
                },
                "demographics": demographics,
            },
            "narrative": {
                "summary": self._narrative(rec, industry_code, survival_prob),
                "generator": "rule_based",
            },
            "detail": self._detail(rec, int(sangwon_code), str(industry_code)),
            "meta": {
                "confidence": _confidence(store_count),
                "sampleSize": _i(store_count) or 0,
                "dataAsOf": self.data_as_of,
                "sources": self.sources,
            },
        }
        return result

    def _narrative(self, rec, industry_code, survival_prob) -> str:
        parts = []
        name = rec.get("상권_코드_명") or "이 상권"
        ind = next((i["name"] for i in self.industries if i["code"] == industry_code), "해당 업종")
        pct = _f(rec.get("예상매출_백분위"))
        if pct is not None:
            if pct >= 70:
                parts.append(f"{name}의 {ind} 예상 매출은 동일 업종 상권 중 상위 {round(100 - pct)}% 수준으로 높은 편입니다.")
            elif pct >= 40:
                parts.append(f"{name}의 {ind} 예상 매출은 동일 업종 상권 중 중위권({round(pct)}백분위) 수준입니다.")
            else:
                parts.append(f"{name}의 {ind} 예상 매출은 동일 업종 상권 중 하위권({round(pct)}백분위)으로 신중한 검토가 필요합니다.")
        comp = _f(rec.get("점포당_유동인구"))
        if comp is not None and comp > 0:
            parts.append("점포당 유동인구가 확보되어 있어 기본 수요 대비 경쟁 여건을 함께 살펴볼 만합니다.")
        if survival_prob is not None:
            if survival_prob >= 0.6:
                parts.append(f"동일 업종의 실측 폐업률 기준 3년 생존율은 약 {round(survival_prob*100)}%로 상대적으로 안정적입니다.")
            else:
                parts.append(f"동일 업종의 실측 폐업률 기준 3년 생존율은 약 {round(survival_prob*100)}%로 폐업 위험을 고려해야 합니다.")
        return " ".join(parts) if parts else "데이터 기반 해석을 생성할 수 없습니다."

    # ---- 상세 분석 (golmok 벤치마크 확장) ----
    @staticmethod
    def _trend_points(rows: list, field: str, max_n: int | None = None) -> list:
        pts = [
            {"quarter": _quarter_label(r["yq"] // 10, r["yq"] % 10), "value": _f(r.get(field))}
            for r in rows if _f(r.get(field)) is not None
        ]
        return pts[-max_n:] if max_n else pts

    @staticmethod
    def _delta(rows: list, field: str) -> dict:
        """최신 분기 값 대비 전분기/전년동분기 값 (없으면 None)."""
        if not rows:
            return {"prev": None, "yoy": None}
        latest_yq = rows[-1]["yq"]
        by_yq = {r["yq"]: _f(r.get(field)) for r in rows}
        prev_yq = latest_yq - 1 if latest_yq % 10 > 1 else (latest_yq // 10 - 1) * 10 + 4
        return {"prev": by_yq.get(prev_yq), "yoy": by_yq.get(latest_yq - 10)}

    def _detail(self, rec, sangwon_code: int, industry_code: str) -> dict:
        """
        리포트 상세 지표 — '클리핑 전 원본(raw CSV)' 값 기반 (모델 예측과 구분).
        rec(학습용 스냅샷)은 극단치 클리핑이 적용돼 추이·비교가 왜곡되므로 쓰지 않는다.
        """
        key = (int(sangwon_code), str(industry_code))
        rows = self.hist_by_key.get(key, [])
        foot_rows = self.foot_hist_by_sangwon.get(int(sangwon_code), [])
        srow = self.sales_latest.get(key) or {}
        strow = self.store_latest.get(key) or {}
        prow = self.pop_latest.get(int(sangwon_code)) or {}

        sales_total = _f(srow.get("당월_매출_금액"))
        stores_col = "전체_점포_수" if "전체_점포_수" in strow else "점포_수"
        store_count = _f(strow.get(stores_col)) or 0
        franchise = _f(strow.get("프랜차이즈_점포_수"))
        general = _f(strow.get("일반_점포_수"))
        if general is None and franchise is not None and store_count:
            general = store_count - franchise
        per_store = _i(sales_total / store_count) if (sales_total is not None and store_count) else None

        sales_delta = self._delta(rows, "sales")
        store_delta = self._delta(rows, "stores")
        foot_delta = self._delta(foot_rows, "foot")

        # 3단 비교 (이 상권 / 같은 자치구 상권 합 / 서울 전 상권 합)
        gu_name = self.sangwon_meta.get(int(sangwon_code), {}).get("gu")
        se = self.agg_seoul.get(str(industry_code)) or {}
        gu = (self.agg_gu.get((str(gu_name), str(industry_code))) or {}) if gu_name else {}

        def _per_store_of(agg):
            st, sa = _f(agg.get("stores")), _f(agg.get("sales"))
            return _i(sa / st) if (st and sa is not None and st > 0) else None

        return {
            "sales": {
                "monthlyTotalKRW": _i(sales_total),
                "perStoreKRW": per_store,
                "byDay": _ratio_slices(srow, SALES_DAY_COLS, DAY_LABELS),
                "byTime": _ratio_slices(srow, SALES_TIME_COLS, TIME_LABELS),
                "byGender": _ratio_slices(srow, SALES_GENDER_COLS, GENDER_LABELS),
                "byAge": _ratio_slices(srow, [c for c, _ in AGE_SALES_BANDS],
                                       [b for _, b in AGE_SALES_BANDS]),
                "trend": self._trend_points(rows, "sales"),
                "prev": sales_delta["prev"],
                "yoy": sales_delta["yoy"],
                "basis": "card_estimate",
            },
            "store": {
                "openCount": _i(strow.get("개업_점포_수")),
                "openRate": _f(strow.get("개업_율")),
                "closeCount": _i(strow.get("폐업_점포_수")),
                "closeRate": _f(strow.get("폐업_률")),
                "franchiseCount": _i(franchise),
                "generalCount": _i(general),
                "trend": self._trend_points(rows, "stores"),
                "prev": store_delta["prev"],
                "yoy": store_delta["yoy"],
            },
            "footTraffic": {
                "byDay": _ratio_slices(prow, POP_DAY_COLS, DAY_LABELS),
                "byTime": _ratio_slices(prow, POP_TIME_COLS, TIME_LABELS),
                "byGender": _ratio_slices(prow, POP_GENDER_COLS, GENDER_LABELS),
                "trend": self._trend_points(foot_rows, "foot", FOOT_TREND_MAX_QUARTERS),
                "prev": foot_delta["prev"],
                "yoy": foot_delta["yoy"],
                "granularity": "sangwon",
            },
            "comparison": {
                "guName": gu_name,
                "storeCount": {
                    "sangwon": _i(store_count) if store_count else None,
                    "gu": _i(gu.get("stores")),
                    "seoul": _i(se.get("stores")),
                },
                "perStoreSalesKRW": {
                    "sangwon": per_store,
                    "gu": _per_store_of(gu),
                    "seoul": _per_store_of(se),
                },
                "note": "상권 단위 데이터 집계 기준 (자치구=구 내 상권 합, 서울=전체 상권 합)",
            },
            "safety": self._safety(gu_name),
        }

    def _safety(self, gu_name: str | None) -> dict | None:
        """치안 참고 — 자치구 5대 범죄 (crime.csv 로드 시에만; 기회점수에는 미반영)."""
        cs = self.crime_stats
        if not cs or not gu_name:
            return None
        gu = cs["byGu"].get(str(gu_name))
        if not gu:
            return None
        pop = cs["popByGu"].get(str(gu_name))
        per100k = round(gu["total"] / pop * 100_000, 1) if pop else None
        return {
            "year": cs["year"],
            "guName": gu_name,
            "totalIncidents": gu["total"],
            "byType": gu["byType"],
            "rankAmongGus": cs["rankByGu"].get(str(gu_name)),
            "guCount": cs["guCount"],
            "seoulAvgIncidents": round(cs["seoulAvgTotal"], 1) if cs["seoulAvgTotal"] else None,
            "per100k": per100k,
            "granularity": "gu",
            "basis": "police_5crimes",
        }

    # ---- 지역 우선: 상권 내 업종 랭킹 (위치 먼저 플로우) ----
    def _pack_industry_row(self, rec) -> dict:
        icode = str(rec.get("서비스_업종_코드"))
        # 점포수는 노출 지표 — 클리핑 전 원본(raw) 우선 (predict()와 일치)
        sc = _i(rec.get("상권_코드"))
        strow = self.store_latest.get((sc, icode)) or {}
        _stores_col = "전체_점포_수" if "전체_점포_수" in strow else "점포_수"
        _raw_stores = _f(strow.get(_stores_col))
        store_count = _raw_stores if _raw_stores is not None else (_f(rec.get("점포_수")) or 0)
        franchise = _f(strow.get("프랜차이즈_점포_수"))
        if franchise is None:
            franchise = _f(rec.get("프랜차이즈_점포_수"))
        fr = round(franchise / store_count, 4) if (franchise is not None and store_count) else None
        pct = _f(rec.get("예상매출_백분위"))
        return {
            "code": icode,
            "name": rec.get("서비스_업종_코드_명"),
            "monthlyEstimateKRW": _i(rec.get("예상_매출")) or 0,
            "salesPercentile": round(pct, 1) if pct is not None else None,
            "survivalProbability": self.survival_by_industry.get(icode),
            "storeCount": _i(store_count),
            "franchiseRatio": fr,
            "opportunityScore": round(_f(rec.get("상권내_기회점수")) or 0.0, 1),
        }

    def _pack_sangwon_industries(self, code: int, sub: pd.DataFrame) -> dict:
        sango = self.sangwon_meta.get(int(code), {})
        items = [self._pack_industry_row(r) for r in sub.to_dict("records")]
        # 기본 정렬: 창업기회점수 내림차순 (웹에서 매출순 토글로 재정렬 가능)
        items.sort(key=lambda x: x["opportunityScore"], reverse=True)
        foot = _i(sub.iloc[0].get("총_유동인구_수")) if len(sub) else None
        return {
            "sangwon": {
                "code": int(code),
                "name": sango.get("name"),
                "category": sango.get("category"),
                "gu": sango.get("gu"),
                "dong": sango.get("dong"),
                "lat": sango.get("lat"),
                "lon": sango.get("lon"),
                "footTraffic": foot,
            },
            "dataAsOf": self.data_as_of,
            "survivalGranularity": SURVIVAL_GRANULARITY,
            "industryCount": len(items),
            "industries": items,
        }

    def sangwon_industries(self, sangwon_code: int) -> dict:
        """특정 상권의 업종별 요약(매출·생존율·경쟁·기회점수)을 랭킹으로 반환."""
        code = int(sangwon_code)
        sub = self.snap[self.snap["상권_코드"] == code]
        return self._pack_sangwon_industries(code, sub)

    def _all_sangwon_industries(self) -> dict:
        """전체 상권 → 업종 랭킹 사전계산 (정적 산출물 by-sangwon.json.gz 용)."""
        table = {}
        for code, sub in self.snap.groupby("상권_코드"):
            payload = self._pack_sangwon_industries(int(code), sub)
            if payload["industries"]:
                table[str(int(code))] = payload
        return table

    # ---- exports (히트맵/메타 정적 산출물) ----
    def write_exports(self, out_dir: str = EXPORTS_DIR, verbose: bool = True,
                      include_analyze: bool = False):
        os.makedirs(os.path.join(out_dir, "meta"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "heatmap"), exist_ok=True)

        with open(os.path.join(out_dir, "meta", "industries.json"), "w", encoding="utf-8") as f:
            json.dump(self.meta_industries(), f, ensure_ascii=False)
        with open(os.path.join(out_dir, "meta", "sangwons.json"), "w", encoding="utf-8") as f:
            json.dump(self.meta_sangwons(), f, ensure_ascii=False)

        n = 0
        for ind in self.industries:
            code = ind["code"]
            sub = self.snap[self.snap["서비스_업종_코드"] == code]
            cells = []
            for rec in sub.to_dict("records"):
                sc = _i(rec.get("상권_코드"))
                m = self.sangwon_meta.get(sc, {})
                cells.append({
                    "sangwonCode": sc,
                    "sangwonName": m.get("name"),
                    "gu": m.get("gu"),
                    "lat": m.get("lat"),
                    "lon": m.get("lon"),
                    "survivalProbability": self.survival_by_industry.get(code),
                    "monthlyEstimateKRW": _i(rec.get("예상_매출")),
                    "salesPercentile": round(_f(rec.get("예상매출_백분위")), 1)
                    if _f(rec.get("예상매출_백분위")) is not None else None,
                })
            payload = {
                "industryCode": code,
                "industryName": ind["name"],
                "dataAsOf": self.data_as_of,
                "survivalGranularity": SURVIVAL_GRANULARITY,
                "cells": cells,
            }
            with open(os.path.join(out_dir, "heatmap", f"{code}.json"), "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            n += 1

        # analyze/ : 상권×업종 단건 예측 원천 수치를 업종별 파일에 미리 계산해 둔다.
        # (웹 데모가 모델 서버 없이도 실데이터로 /api/analyze 를 응답하기 위한 정적 폴백)
        na = 0
        if include_analyze:
            adir = os.path.join(out_dir, "analyze")
            os.makedirs(adir, exist_ok=True)
            for ind in self.industries:
                code = ind["code"]
                sub = self.snap[self.snap["서비스_업종_코드"] == code]
                payload = {}
                for rec in sub.to_dict("records"):
                    sc = _i(rec.get("상권_코드"))
                    if sc is None:
                        continue
                    payload[str(sc)] = self.predict(sc, code)
                # gzip 압축 저장 (용량↓). 웹 라우트가 zlib로 해제해서 읽는다.
                with gzip.open(os.path.join(adir, f"{code}.json.gz"), "wt", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False)
                na += 1

        # by-sangwon.json.gz : 지역 우선 뷰 (상권 → 업종 랭킹). 단일 gzip(상권코드→payload).
        by_sangwon = self._all_sangwon_industries()
        with gzip.open(os.path.join(out_dir, "by-sangwon.json.gz"), "wt", encoding="utf-8") as f:
            json.dump(by_sangwon, f, ensure_ascii=False)
        nby = len(by_sangwon)

        if verbose:
            extra = f" + analyze {na}개 업종" if include_analyze else ""
            print(f"  exports 작성 완료: meta 2개 + heatmap {n}개 업종 "
                  f"+ by-sangwon {nby}개 상권{extra} -> {out_dir}")


# ------------------------------------------------------------------
# 빌드
# ------------------------------------------------------------------
def build_serving(verbose: bool = True) -> ServingData:
    t0 = time.time()
    if verbose:
        print("[serving] 원본 데이터 로드/전처리/병합 중...")
    raw = load_all_data(verbose=False)
    processed = preprocess_all(raw, verbose=False)
    feature_df = build_feature_table(
        processed["sales"], processed["population"], processed["store"], processed["area"],
        verbose=False,
    )

    bundle = load_model()
    model_name = bundle.get("model_name", "unknown")

    # 상권×업종 최신 스냅샷 (업종코드 기준 중복 제거로 조회 키 유일성 보장)
    snap = get_latest_snapshot(feature_df).copy()
    if "서비스_업종_코드" in snap.columns and "상권_코드" in snap.columns:
        snap = snap.drop_duplicates(subset=["상권_코드", "서비스_업종_코드"], keep="last")

    # 예상 매출 예측 + 업종 내 백분위
    snap["예상_매출"] = predict_sales(snap, bundle)
    snap["예상매출_백분위"] = (
        snap.groupby("서비스_업종_코드")["예상_매출"].rank(pct=True) * 100
    )

    # 지역 우선 뷰용: '상권 내' 업종 간 창업기회점수 (상권별로 컴포넌트 재정규화).
    # 유동인구(총_유동인구_수)는 상권 단위라 업종 간 동일 → 상수(50)로 취급하고,
    # 예상매출·경쟁완화(점포당 유동인구)·폐업위험으로 업종 간 변별한다.
    def _norm100(s: pd.Series) -> pd.Series:
        mn, mx = s.min(), s.max()
        if pd.isna(mn) or pd.isna(mx) or mx == mn:
            return pd.Series(50.0, index=s.index)
        return (s - mn) / (mx - mn) * 100.0

    g = snap.groupby("상권_코드")
    sales_score = g["예상_매출"].transform(_norm100)
    comp_score = (
        g["점포당_유동인구"].transform(_norm100)
        if "점포당_유동인구" in snap.columns else pd.Series(50.0, index=snap.index)
    )
    risk_score = (
        g["폐업_률"].transform(_norm100)
        if "폐업_률" in snap.columns else pd.Series(0.0, index=snap.index)
    )
    snap["_상권내_raw기회"] = (
        sales_score * 0.40 + 50.0 * 0.25 + comp_score * 0.20 - risk_score * 0.15
    )
    snap["상권내_기회점수"] = snap.groupby("상권_코드")["_상권내_raw기회"].transform(_norm100)

    # 업종 단위(서울 전체) 평균 폐업률 → 3년 생존율
    survival_by_industry = {}
    if "폐업_률" in snap.columns:
        grp = snap.groupby("서비스_업종_코드")["폐업_률"].mean()
        survival_by_industry = {str(k): survival_from_closure(v) for k, v in grp.items()}

    # 데이터 기준 시점
    if "기준_년_코드" in snap.columns and "기준_분기_코드" in snap.columns:
        tk = (snap["기준_년_코드"] * 10 + snap["기준_분기_코드"])
        latest = int(tk.max())
        data_as_of = _quarter_label(latest // 10, latest % 10)
    else:
        data_as_of = "unknown"

    # 상권 메타 (영역 데이터에서 좌표 변환)
    area = processed["area"].copy()
    lat, lon = batch_tm_to_latlon(area["엑스좌표_값"], area["와이좌표_값"])
    area["_lat"] = lat
    area["_lon"] = lon
    sangwon_meta = {}
    for rec in area.to_dict("records"):
        code = _i(rec.get("상권_코드"))
        if code is None:
            continue
        sangwon_meta[code] = {
            "name": rec.get("상권_코드_명"),
            "category": rec.get("상권_구분_코드_명"),
            "gu": rec.get("자치구_코드_명"),
            "dong": rec.get("행정동_코드_명"),
            "lat": _f(rec.get("_lat")),
            "lon": _f(rec.get("_lon")),
        }

    # 업종 목록 (매출 데이터가 있는 업종만 = /predict 가능한 업종)
    ind_pairs = (
        snap[["서비스_업종_코드", "서비스_업종_코드_명"]]
        .dropna().drop_duplicates().sort_values("서비스_업종_코드")
    )
    industries = [{"code": str(c), "name": str(n)} for c, n in ind_pairs.itertuples(index=False)]

    # 상세 분석 소스 — 클리핑 전 원본(raw)에서 구축 (추이·증감·비교의 정직성)
    gu_by_sangwon = {code: m.get("gu") for code, m in sangwon_meta.items()}
    detail_sources = _build_detail_sources(raw, gu_by_sangwon)

    # 치안 참고 (자치구 5대 범죄) — crime.csv 있으면 로드, 없으면 None(웹이 예시 폴백)
    known_gus = {m.get("gu") for m in sangwon_meta.values() if m.get("gu")}
    detail_sources["crime_stats"] = _load_crime_stats(known_gus, verbose=verbose)

    serving = ServingData(
        snap=snap, sangwon_meta=sangwon_meta, industries=industries,
        survival_by_industry=survival_by_industry, data_as_of=data_as_of, model_name=model_name,
        detail_sources=detail_sources,
    )
    if verbose:
        print(f"[serving] 빌드 완료: {len(snap):,}개 상권×업종, "
              f"업종 {len(industries)}개, 상권(영역) {len(sangwon_meta)}개, "
              f"기준 {data_as_of}, 모델 {model_name} ({time.time()-t0:.1f}s)")
    return serving


if __name__ == "__main__":
    s = build_serving(verbose=True)

    # --- 진단: 생존율 분포 / 좌표 범위 / 예시 조회 ---
    print("\n[진단] 업종별 3년 생존율 분포")
    vals = sorted(s.survival_by_industry.values())
    if vals:
        import statistics
        buckets = {"safe(>=0.60)": 0, "caution(0.45~0.60)": 0, "risk(<0.45)": 0}
        for v in vals:
            if v >= 0.60:
                buckets["safe(>=0.60)"] += 1
            elif v >= 0.45:
                buckets["caution(0.45~0.60)"] += 1
            else:
                buckets["risk(<0.45)"] += 1
        print(f"  min={vals[0]:.3f} median={statistics.median(vals):.3f} max={vals[-1]:.3f}")
        print(f"  버킷: {buckets}")

    lats = [m["lat"] for m in s.sangwon_meta.values() if m["lat"] is not None]
    lons = [m["lon"] for m in s.sangwon_meta.values() if m["lon"] is not None]
    if lats and lons:
        print(f"\n[진단] 좌표 범위 lat {min(lats):.4f}~{max(lats):.4f}, lon {min(lons):.4f}~{max(lons):.4f}")
        print(f"  (서울 대략 lat 37.4~37.7, lon 126.8~127.2 이면 정상)")

    print("\n[진단] 예시 상권/업종")
    print("  업종 예시:", s.industries[:3])
    sample_sg = s.meta_sangwons()["sangwons"][:2]
    print("  상권 예시:", sample_sg)
    if sample_sg:
        code0 = sample_sg[0]["code"]
        ind0 = s.industries[0]["code"]
        import pprint
        print(f"\n[진단] predict(sangwon={code0}, industry={ind0}):")
        pprint.pprint(s.predict(code0, ind0), width=110, sort_dicts=False)
