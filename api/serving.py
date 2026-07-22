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
                 data_as_of: str, model_name: str):
        self.snap = snap
        self.sangwon_meta = sangwon_meta          # {상권_코드(int): {...}}
        self.industries = industries              # [{code, name}]
        self.survival_by_industry = survival_by_industry  # {업종코드: prob}
        self.data_as_of = data_as_of
        self.model_name = model_name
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

        store_count = _f(rec.get("점포_수")) or 0
        total_pop = _f(rec.get("총_유동인구_수"))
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

    # ---- 지역 우선: 상권 내 업종 랭킹 (위치 먼저 플로우) ----
    def _pack_industry_row(self, rec) -> dict:
        icode = str(rec.get("서비스_업종_코드"))
        store_count = _f(rec.get("점포_수")) or 0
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

    serving = ServingData(
        snap=snap, sangwon_meta=sangwon_meta, industries=industries,
        survival_by_industry=survival_by_industry, data_as_of=data_as_of, model_name=model_name,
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
