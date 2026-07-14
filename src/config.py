# -*- coding: utf-8 -*-
"""
config.py
서울 열린데이터광장 Open API 설정

✅ 아래 4개 데이터셋의 서비스명(SERVICE_NAMES)은 이미 확인되어 채워져 있습니다.
   - 추정매출-상권   : VwsmTrdarSelngQq
   - 길단위인구-상권 : VwsmTrdarFlpopQq
   - 점포-상권      : VwsmTrdarStorQq
   - 영역-상권      : TbgisTrdarRelm (분기 구분 없음)

⚠️ SEOUL_API_KEY 는 코드에 넣지 않고 환경변수로만 주입합니다.
   실행 전에 아래처럼 설정해주세요.

   (PowerShell)  $env:SEOUL_API_KEY = "발급받은키"
   (bash)        export SEOUL_API_KEY="발급받은키"

   키 발급: 서울열린데이터광장 로그인 > 마이페이지 > 인증키 재발급

바로 실행하려면:

    cd src
    python api_loader.py

성공하면 data/raw/sales.csv, population.csv, store.csv, area.csv 가 생성됩니다.
(이후 train_model.py, app.py는 기존과 동일하게 이 CSV들을 사용합니다.)

수집 기간을 바꾸고 싶다면 아래 QUARTERS_TO_FETCH 리스트를 조정하세요.
"""

import os

# 프로젝트 루트의 .env 파일이 있으면 자동 로드 (SEOUL_API_KEY 주입 편의).
# .env 는 .gitignore 대상이라 커밋되지 않는다. python-dotenv 미설치 시 조용히 건너뛴다.
try:
    from dotenv import load_dotenv

    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    load_dotenv(os.path.join(_ROOT, ".env"))
except ImportError:
    pass

# 1) 인증키 (환경변수 SEOUL_API_KEY 로만 주입, 코드에는 절대 하드코딩하지 않는다)
SEOUL_API_KEY = os.environ.get("SEOUL_API_KEY", "")

# 2) 데이터셋별 Open API 서비스명 (확인 완료)
SERVICE_NAMES = {
    "sales": "VwsmTrdarSelngQq",       # 추정매출-상권 (OA-15572)
    "population": "VwsmTrdarFlpopQq",  # 길단위인구-상권 (OA-15568)
    "store": "VwsmTrdarStorQq",        # 점포-상권 (OA-15577)
    "area": "TbgisTrdarRelm",          # 영역-상권 (OA-15560) — 분기 구분 없음
}

# API 기본 요청 주소
BASE_URL = "http://openapi.seoul.go.kr:8088"

# 한 번 요청으로 가져올 수 있는 최대 행 수 (서울열린데이터광장 정책상 보통 1,000건)
PAGE_SIZE = 1000

# 추정매출/유동인구/점포 데이터는 상권 x 업종 x 분기 조합이 매우 많아
# 전체를 한 번에 받으면 시간이 오래 걸리거나 트래픽 제한에 걸릴 수 있다.
# URL 끝에 기준_년분기_코드(예: 20241 = 2024년 1분기)를 붙이면 해당 분기만 받을 수 있어
# 아래처럼 분기 단위로 나눠 받는 것을 기본값으로 한다. 필요에 맞게 조정해서 사용하면 된다.
# (area 데이터처럼 분기 구분이 없는 데이터셋은 자동으로 이 옵션이 무시된다)
QUARTERS_TO_FETCH = [
    "20231", "20232", "20233", "20234",
    "20241", "20242", "20243", "20244",
    "20251", "20252",
]
