# -*- coding: utf-8 -*-
"""
app.py
AI 기반 창업 기회 상권 추천 모델 - Streamlit 웹앱

기존 상권분석 서비스는 매출/유동인구/점포 수 데이터를 "보여주는" 데 그치지만,
본 서비스는 머신러닝 기반 매출 예측과 경쟁밀도 분석을 결합하여
수요 대비 공급이 부족한 "창업 기회 상권"을 직접 추천한다.
"""

import os
import sys

import pandas as pd
import streamlit as st

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.append(SRC_DIR)

from utils import batch_tm_to_latlon  # noqa: E402
from data_loader import load_all_data  # noqa: E402
from preprocess import preprocess_all  # noqa: E402
from feature_engineering import build_feature_table  # noqa: E402
from train_model import train, load_model, MODEL_PATH  # noqa: E402
from recommend import recommend_top_n, STRATEGY_WEIGHTS  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed", "feature_table.parquet")

st.set_page_config(
    page_title="AI 기반 창업 기회 상권 추천 모델",
    page_icon="🏙️",
    layout="wide",
)


# ------------------------------------------------------------------
# 데이터 / 모델 로드 (캐시)
# ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_feature_table():
    """원본 CSV -> 전처리 -> feature engineering 까지 수행한 결과를 캐싱."""
    if os.path.exists(PROCESSED_PATH):
        return pd.read_parquet(PROCESSED_PATH)

    raw = load_all_data(verbose=False)
    if raw.get("sales") is None:
        return None

    processed = preprocess_all(raw, verbose=False)
    feature_df = build_feature_table(
        processed["sales"], processed["population"], processed["store"], processed["area"],
        verbose=False,
    )

    try:
        os.makedirs(os.path.dirname(PROCESSED_PATH), exist_ok=True)
        feature_df.to_parquet(PROCESSED_PATH, index=False)
    except Exception:
        pass  # parquet 엔진이 없어도 앱 동작에는 지장 없음

    return feature_df


@st.cache_resource(show_spinner=False)
def get_model_bundle(feature_df: pd.DataFrame):
    if os.path.exists(MODEL_PATH):
        return load_model(MODEL_PATH)
    return train(feature_df, save_model=True)


# ------------------------------------------------------------------
# 사이드바
# ------------------------------------------------------------------
def render_sidebar(feature_df: pd.DataFrame):
    st.sidebar.header("🔎 추천 조건 설정")

    if "서비스_업종_코드_명" in feature_df.columns:
        industries = sorted(feature_df["서비스_업종_코드_명"].dropna().unique().tolist())
    else:
        industries = ["카페", "한식음식점", "분식", "편의점", "미용실"]

    default_idx = 0
    industry = st.sidebar.selectbox("업종 선택", industries, index=default_idx)

    strategy = st.sidebar.selectbox(
        "추천 전략 선택",
        list(STRATEGY_WEIGHTS.keys()),
        index=0,
        help=(
            "균형형: 매출/유동인구/경쟁/폐업위험을 균형있게 고려\n"
            "고매출형: 예상 매출 비중을 크게 반영\n"
            "저경쟁형: 경쟁 완화(점포당 유동인구) 비중을 크게 반영\n"
            "안정형: 폐업위험 회피를 가장 크게 반영"
        ),
    )

    top_n = st.sidebar.slider("추천 상권 개수", min_value=3, max_value=10, value=5)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "전략별 가중치\n\n" +
        "\n".join(
            f"- {k}: 매출{int(v['sales']*100)}% / 유동인구{int(v['population']*100)}% "
            f"/ 경쟁완화{int(v['competition']*100)}% / 폐업위험{int(v['risk']*100)}%"
            for k, v in STRATEGY_WEIGHTS.items()
        )
    )

    return industry, strategy, top_n


# ------------------------------------------------------------------
# 메인 화면 구성요소
# ------------------------------------------------------------------
def render_header():
    st.title("🏙️ AI 기반 창업 기회 상권 추천 모델")
    st.markdown(
        """
> **기존 상권분석 서비스는 매출·유동인구·점포 수 데이터를 보여주는 데 그치지만,
> 본 프로젝트는 머신러닝 기반 매출 예측과 경쟁밀도 분석을 결합하여
> 수요 대비 공급이 부족한(=포화되지 않은) 창업 기회 상권을 직접 추천합니다.**

이 서비스는 단순 대시보드가 아니라, **"어느 상권에 들어가야 하는가"** 라는
창업자의 실제 의사결정 질문에 답하는 것을 목표로 합니다.
        """
    )
    st.divider()


def render_result_table(result: pd.DataFrame):
    st.subheader("📋 추천 상권 Top 리스트")

    display_df = result.copy()
    display_df["예상_월매출"] = display_df["예상_월매출"].apply(
        lambda v: f"{v:,.0f} 원" if pd.notna(v) else "-"
    )
    display_df["20_30대_유동인구_비율"] = display_df["20_30대_유동인구_비율"].apply(
        lambda v: f"{v*100:.1f}%" if pd.notna(v) else "-"
    )
    display_df["창업기회점수"] = display_df["창업기회점수"].apply(
        lambda v: f"{v:.1f}점" if pd.notna(v) else "-"
    )

    show_cols = [
        "순위", "상권명", "자치구명", "행정동명", "상권_구분", "업종명",
        "예상_월매출", "총_유동인구", "20_30대_유동인구_비율", "점포_수",
        "점포당_유동인구", "경쟁강도", "폐업률", "프랜차이즈_비율", "창업기회점수",
    ]
    show_cols = [c for c in show_cols if c in display_df.columns]
    st.dataframe(display_df[show_cols], use_container_width=True, hide_index=True)


def render_metric_cards(result: pd.DataFrame):
    st.subheader("📊 추천 상권 핵심 지표")
    for _, row in result.iterrows():
        with st.container(border=True):
            st.markdown(f"**#{int(row['순위'])} {row['상권명']}** "
                        f"({row.get('자치구명','-')} {row.get('행정동명','-')})")
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("예상 월매출", f"{row['예상_월매출']:,.0f}원" if pd.notna(row['예상_월매출']) else "-")
            c2.metric("창업기회점수", f"{row['창업기회점수']:.1f}점" if pd.notna(row['창업기회점수']) else "-")
            c3.metric("총 유동인구", f"{row['총_유동인구']:,.0f}명" if pd.notna(row['총_유동인구']) else "-")
            c4.metric("경쟁강도", f"{row['경쟁강도']:.4f}" if pd.notna(row['경쟁강도']) else "-")
            c5.metric("폐업률", f"{row['폐업률']:.2f}%" if pd.notna(row['폐업률']) else "-")
            st.caption(f"💡 {row['추천_이유']}")


def render_map(result: pd.DataFrame):
    st.subheader("🗺️ 추천 상권 지도")

    if "엑스좌표_값" not in result.columns or "와이좌표_값" not in result.columns:
        st.info("상권 영역(좌표) 데이터가 없어 지도를 표시할 수 없습니다. data/raw/area.csv 를 확인해주세요.")
        return

    try:
        import folium
        from streamlit_folium import st_folium
    except ImportError:
        st.info("folium / streamlit-folium 패키지가 설치되어 있지 않아 지도를 표시할 수 없습니다.")
        return

    lat, lon = batch_tm_to_latlon(result["엑스좌표_값"], result["와이좌표_값"])
    map_df = result.copy()
    map_df["lat"] = lat
    map_df["lon"] = lon
    map_df = map_df.dropna(subset=["lat", "lon"])

    if map_df.empty:
        st.info("좌표 변환에 실패하여 지도를 표시할 수 없습니다. (pyproj 설치 여부를 확인해주세요)")
        return

    center = [map_df["lat"].mean(), map_df["lon"].mean()]
    fmap = folium.Map(location=center, zoom_start=12, tiles="cartodbpositron")

    rank_colors = ["#DC2626", "#F59E0B", "#10B981", "#3B82F6", "#8B5CF6",
                   "#EC4899", "#14B8A6", "#F97316", "#6366F1", "#84CC16"]

    for _, row in map_df.iterrows():
        rank = int(row["순위"])
        color = rank_colors[(rank - 1) % len(rank_colors)]
        popup_html = (
            f"<b>#{rank} {row['상권명']}</b><br>"
            f"예상 월매출: {row['예상_월매출']:,.0f}원<br>"
            f"창업기회점수: {row['창업기회점수']:.1f}점"
        )
        folium.Marker(
            location=[row["lat"], row["lon"]],
            popup=folium.Popup(popup_html, max_width=250),
            tooltip=f"{rank}위 {row['상권명']}",
            icon=folium.DivIcon(html=f"""
                <div style="background-color:{color};color:white;border-radius:50%;
                width:28px;height:28px;display:flex;align-items:center;justify-content:center;
                font-weight:bold;border:2px solid white;box-shadow:0 0 3px rgba(0,0,0,0.5);">
                {rank}</div>"""),
        ).add_to(fmap)

    st_folium(fmap, width=None, height=500, returned_objects=[])


def render_model_performance(model_bundle: dict):
    st.subheader("⚙️ 모델 성능 지표")

    st.caption(f"사용 모델: **{model_bundle.get('model_name', '알 수 없음')}**")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**랜덤 Split 성능**")
        rm = model_bundle.get("random_split_metrics")
        if rm:
            st.write(f"- MAE: {rm['MAE']:,.0f} 원")
            st.write(f"- RMSE: {rm['RMSE']:,.0f} 원")
            st.write(f"- R²: {rm['R2']:.4f}")
            if pd.notna(rm.get("MAPE", float('nan'))):
                st.write(f"- MAPE: {rm['MAPE']:.2f} %")
        else:
            st.write("성능 정보 없음")

    with col2:
        st.markdown("**시간 기반 Split 성능** (과거 분기 학습 → 최근 분기 예측)")
        tm = model_bundle.get("time_split_metrics")
        if tm:
            st.write(f"- MAE: {tm['MAE']:,.0f} 원")
            st.write(f"- RMSE: {tm['RMSE']:,.0f} 원")
            st.write(f"- R²: {tm['R2']:.4f}")
            if pd.notna(tm.get("MAPE", float('nan'))):
                st.write(f"- MAPE: {tm['MAPE']:.2f} %")
        else:
            st.write("시점(년/분기) 정보가 부족해 시간 기반 검증을 수행하지 못했습니다.")

    imp_df = model_bundle.get("feature_importance")
    if imp_df is not None and len(imp_df) > 0:
        st.markdown("**Feature Importance (Top 15)**")
        top = imp_df.head(15).set_index("feature")
        st.bar_chart(top["importance"])


# ------------------------------------------------------------------
# 메인
# ------------------------------------------------------------------
def main():
    render_header()

    with st.spinner("데이터를 불러오는 중입니다..."):
        feature_df = get_feature_table()

    if feature_df is None or feature_df.empty:
        st.error(
            "학습에 필요한 데이터를 찾을 수 없습니다.\n\n"
            "`data/raw/` 폴더에 다음 파일을 넣어주세요:\n"
            "- sales.csv (추정매출)\n- population.csv (유동인구)\n"
            "- store.csv (점포)\n- area.csv (상권 영역)\n\n"
            "파일명은 src/data_loader.py 의 FILE_NAMES 에서 변경할 수 있습니다."
        )
        st.stop()

    industry, strategy, top_n = render_sidebar(feature_df)

    with st.spinner("모델을 불러오는 중입니다 (최초 실행 시 학습에 시간이 걸릴 수 있습니다)..."):
        try:
            model_bundle = get_model_bundle(feature_df)
        except Exception as e:
            st.error(f"모델 학습/로드 중 오류가 발생했습니다: {e}")
            st.stop()

    st.success(
        f"**'{industry}'** 업종에 대해 **'{strategy}'** 전략 기준으로 "
        f"창업 기회 상권 Top {top_n}를 추천합니다."
    )

    try:
        result = recommend_top_n(
            feature_df, model_bundle, service_type=industry,
            strategy=strategy, top_n=top_n, verbose=False,
        )
    except Exception as e:
        st.error(f"추천 계산 중 오류가 발생했습니다: {e}")
        st.stop()

    if result.empty:
        st.warning("해당 조건에 맞는 추천 결과가 없습니다.")
        st.stop()

    render_result_table(result)
    st.divider()
    render_metric_cards(result)
    st.divider()
    render_map(result)
    st.divider()

    st.subheader("📝 추천 이유 요약")
    for _, row in result.iterrows():
        st.markdown(f"**#{int(row['순위'])} {row['상권명']}** — {row['추천_이유']}")
    st.divider()

    render_model_performance(model_bundle)


if __name__ == "__main__":
    main()
