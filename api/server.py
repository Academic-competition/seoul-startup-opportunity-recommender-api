# -*- coding: utf-8 -*-
"""
server.py — 웹 데모(sanggwon-web) 연동 FastAPI 모델 서버

실행:
    (repo 루트에서)
    .venv/Scripts/uvicorn api.server:app --port 8000
    또는
    .venv/Scripts/python -m uvicorn api.server:app --port 8000

엔드포인트 (외부 계약 = web-demo/lib/normalize.ts):
    GET  /                  헬스체크 + 빌드 요약
    POST /predict           {sangwonCode:int, industryCode:str} → 상권×업종 분석 원천 수치
    GET  /meta/industries   업종 목록 {dataAsOf, industries:[{code,name}]}
    GET  /meta/sangwons     상권 목록 {sangwons:[{code,name,category,gu,dong,lat,lon}]}

신호등 grade·면책문구·집계수준 배지는 web-demo의 route handler가 강제 주입하므로
여기서는 생존확률·매출추정치 등 '원천 수치'만 반환한다.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .serving import build_serving, EXPORTS_DIR


class AnalyzeIn(BaseModel):
    sangwonCode: int = Field(..., description="상권 코드 (영역-상권의 상권_코드)")
    industryCode: str = Field(..., min_length=1, description="서비스 업종 코드 (예: CS100001)")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 서버 기동 시 1회: 데이터 로드→전처리→병합→모델 로드→서빙 구조 빌드
    print("[server] 서빙 데이터 빌드 시작...")
    serving = build_serving(verbose=True)
    app.state.serving = serving
    # 히트맵/메타 정적 산출물(exports/) 갱신 — web-demo의 파일 폴백/히트맵용
    try:
        serving.write_exports(EXPORTS_DIR, verbose=True)
    except Exception as e:  # 산출물 실패는 서버 기동을 막지 않는다
        print(f"[server] exports 작성 경고: {e}")
    print("[server] 준비 완료 (http://localhost:8000)")
    yield
    # shutdown: 특별한 정리 불필요


app = FastAPI(title="상권 인사이트 모델 서버", version="1.0.0", lifespan=lifespan)

# 개발 편의용 CORS (실제 연동은 web-demo 서버→모델 서버 간 호출이라 불필요하지만,
# 브라우저에서 직접 디버깅할 때를 위해 허용)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _serving(app: FastAPI):
    s = getattr(app.state, "serving", None)
    if s is None:
        raise HTTPException(status_code=503, detail="서빙 데이터가 아직 준비되지 않았습니다.")
    return s


@app.get("/")
def health():
    s = _serving(app)
    return {
        "status": "ok",
        "model": s.model_name,
        "dataAsOf": s.data_as_of,
        "counts": {
            "sangwonIndustry": len(s._lookup),
            "industries": len(s.industries),
            "sangwons": len(s.sangwon_meta),
        },
    }


@app.post("/predict")
def predict(body: AnalyzeIn):
    s = _serving(app)
    return s.predict(body.sangwonCode, body.industryCode)


@app.get("/meta/industries")
def meta_industries():
    return _serving(app).meta_industries()


@app.get("/meta/sangwons")
def meta_sangwons():
    return _serving(app).meta_sangwons()


@app.get("/sangwon/{code}/industries")
def sangwon_industries(code: int):
    """지역 우선 플로우: 특정 상권의 업종별 요약·랭킹 (매출·생존율·경쟁·기회점수)."""
    return _serving(app).sangwon_industries(code)
