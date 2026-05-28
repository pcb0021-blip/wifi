import math
from pathlib import Path

import pandas as pd
import plotly.express as px
import pydeck as pdk
import streamlit as st

CSV_PATH = Path(__file__).parent / "공공와이파이_20251208_031811.csv"
COLUMNS = ["시도", "시군구", "설치장소주소", "AP명", "위도", "경도"]
LAT_MIN, LAT_MAX = 33, 39
LON_MIN, LON_MAX = 124, 132
KOREA_CENTER = {"latitude": 36.5, "longitude": 127.5, "zoom": 7}
SCATTER_SAMPLE_SIZE = 5000
MAP_MODE_OPTIONS = ["자동(추천)", "히트맵", "육각 집계", "샘플 포인트"]
CARTO_STYLE = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"


def parse_csv_line(line: str) -> list[str] | None:
    parts = line.rstrip("\n").split(",")
    if len(parts) < 6:
        return None

    sido, sigungu = parts[0], parts[1]
    lat, lon = parts[-2], parts[-1]
    middle = parts[2:-2]
    mid = len(middle) // 2
    address = ",".join(middle[:mid])
    ap_name = ",".join(middle[mid:])
    return [sido, sigungu, address, ap_name, lat, lon]


@st.cache_data
def load_data() -> pd.DataFrame:
    rows: list[list[str]] = []
    with CSV_PATH.open(encoding="cp949") as file:
        for line in file:
            parsed = parse_csv_line(line)
            if parsed:
                rows.append(parsed)

    df = pd.DataFrame(rows, columns=COLUMNS)
    return clean_data(df)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["시도", "시군구", "설치장소주소", "AP명"]:
        df[col] = df[col].replace(["null", "NULL", ""], pd.NA).astype("string")

    df["위도"] = pd.to_numeric(df["위도"], errors="coerce")
    df["경도"] = pd.to_numeric(df["경도"], errors="coerce")

    valid_coords = (
        df["위도"].between(LAT_MIN, LAT_MAX)
        & df["경도"].between(LON_MIN, LON_MAX)
    )
    df = df[valid_coords].dropna(subset=["위도", "경도", "시도"])
    df = df.drop_duplicates(subset=["AP명", "위도", "경도"], keep="first")
    return df.reset_index(drop=True)


def apply_filters(
    df: pd.DataFrame,
    sido: str,
    sigungu_list: list[str],
    search_query: str,
) -> pd.DataFrame:
    filtered = df.copy()
    if sido != "전체":
        filtered = filtered[filtered["시도"] == sido]
    if sigungu_list:
        filtered = filtered[filtered["시군구"].isin(sigungu_list)]
    if search_query.strip():
        keyword = search_query.strip()
        filtered = filtered[
            filtered["AP명"].str.contains(keyword, case=False, na=False)
            | filtered["설치장소주소"].str.contains(keyword, case=False, na=False)
        ]
    return filtered


def to_map_data(filtered: pd.DataFrame) -> pd.DataFrame:
    map_data = filtered[["위도", "경도", "AP명", "설치장소주소", "시도", "시군구"]].copy()
    return map_data.rename(
        columns={
            "위도": "lat",
            "경도": "lon",
            "AP명": "ap_name",
            "설치장소주소": "address",
            "시도": "sido",
            "시군구": "sigungu",
        }
    )


def compute_bbox(
    map_data: pd.DataFrame,
    padding_ratio: float = 0.125,
) -> tuple[float, float, float, float]:
    lat_min, lat_max = float(map_data["lat"].min()), float(map_data["lat"].max())
    lon_min, lon_max = float(map_data["lon"].min()), float(map_data["lon"].max())

    if lat_min == lat_max:
        lat_min -= 0.005
        lat_max += 0.005
    if lon_min == lon_max:
        lon_min -= 0.005
        lon_max += 0.005

    lat_pad = (lat_max - lat_min) * padding_ratio
    lon_pad = (lon_max - lon_min) * padding_ratio
    return lat_min - lat_pad, lat_max + lat_pad, lon_min - lon_pad, lon_max + lon_pad


def compute_view_state(filtered: pd.DataFrame, map_mode: str, map_data: pd.DataFrame) -> pdk.ViewState:
    if filtered.empty:
        return pdk.ViewState(**KOREA_CENTER, pitch=0)

    lat_min, lat_max, lon_min, lon_max = compute_bbox(map_data)
    center_lat = (lat_min + lat_max) / 2
    center_lon = (lon_min + lon_max) / 2

    lat_span = lat_max - lat_min
    lon_span = lon_max - lon_min
    lon_span_adj = lon_span * math.cos(math.radians(center_lat))
    max_span = max(lat_span, lon_span_adj, 0.01)

    zoom = math.log2(360 / max_span) - 0.5
    zoom = min(14.0, max(5.5, zoom))

    if len(filtered) == 1:
        zoom = 14.0

    pitch = 40 if map_mode == "육각 집계" else 0
    return pdk.ViewState(
        latitude=center_lat,
        longitude=center_lon,
        zoom=zoom,
        pitch=pitch,
    )


def resolve_map_mode(filtered: pd.DataFrame, user_mode: str) -> str:
    if user_mode != "자동(추천)":
        return user_mode

    count = len(filtered)
    if count == 0:
        return "빈 지도"
    if count <= 800:
        return "샘플 포인트"
    if count <= 8000:
        return "육각 집계"
    return "히트맵"


def compute_layer_params(
    filtered: pd.DataFrame,
    map_mode: str,
    zoom: float,
    map_data: pd.DataFrame,
) -> dict:
    count = len(filtered)
    lat_min, lat_max, lon_min, lon_max = compute_bbox(map_data, padding_ratio=0)
    lat_span = max(lat_max - lat_min, 0.01)
    lon_span = max(lon_max - lon_min, 0.01)
    center_lat = (lat_min + lat_max) / 2
    diagonal_km = math.sqrt(
        (lat_span * 111) ** 2
        + (lon_span * 111 * math.cos(math.radians(center_lat))) ** 2
    )

    if map_mode == "히트맵":
        radius_pixels = int(
            min(80, max(25, 30 + math.log10(max(count, 1)) * 8 - zoom * 2))
        )
        intensity = min(2.0, max(0.8, 0.8 + math.log10(max(count, 1)) / 3))
        return {"radius_pixels": radius_pixels, "intensity": intensity, "threshold": 0.05}

    if map_mode == "육각 집계":
        radius = int(
            min(3000, max(300, diagonal_km * 1000 / max(math.sqrt(count / 50), 1)))
        )
        elevation_scale = int(min(120, max(20, count / max(diagonal_km * 10, 1))))
        return {"radius": radius, "elevation_scale": elevation_scale}

    show_all = count <= 800
    point_radius = max(80, int(6000 / (2**zoom)))
    return {"show_all": show_all, "radius": point_radius}


def spatial_sample(map_data: pd.DataFrame, max_points: int = SCATTER_SAMPLE_SIZE) -> pd.DataFrame:
    if len(map_data) <= max_points:
        return map_data

    lat_min, lat_max = map_data["lat"].min(), map_data["lat"].max()
    lon_min, lon_max = map_data["lon"].min(), map_data["lon"].max()
    lat_span = max(float(lat_max - lat_min), 0.001)
    lon_span = max(float(lon_max - lon_min), 0.001)

    n_bins = min(50, max(20, int(math.sqrt(max_points / 10))))
    sampled = map_data.copy()
    lat_bin = (
        ((sampled["lat"] - lat_min) / lat_span * (n_bins - 1))
        .astype(int)
        .clip(0, n_bins - 1)
    )
    lon_bin = (
        ((sampled["lon"] - lon_min) / lon_span * (n_bins - 1))
        .astype(int)
        .clip(0, n_bins - 1)
    )
    sampled["_grid"] = lat_bin.astype(str) + "_" + lon_bin.astype(str)

    per_cell = max(1, max_points // sampled["_grid"].nunique())
    chunks = [
        group.sample(n=min(len(group), per_cell), random_state=42)
        for _, group in sampled.groupby("_grid")
    ]
    result = pd.concat(chunks).drop(columns="_grid")
    if len(result) > max_points:
        result = result.sample(n=max_points, random_state=42)
    return result.reset_index(drop=True)


def get_map_style() -> str | None:
    try:
        token = st.secrets.get("MAPBOX_API_KEY", "")
        if token:
            return "mapbox://styles/mapbox/light-v9"
    except (KeyError, FileNotFoundError, AttributeError):
        pass
    return CARTO_STYLE


def build_map_caption(
    filtered: pd.DataFrame,
    total_count: int,
    user_mode: str,
    resolved_mode: str,
    view_state: pdk.ViewState,
    display_count: int | None = None,
    selected_sigungu: list[str] | None = None,
) -> str:
    count = len(filtered)
    parts: list[str] = []

    if user_mode == "자동(추천)":
        reason = {
            "히트맵": "전국 밀집도",
            "육각 집계": "구역별 집계",
            "샘플 포인트": "상세 위치",
            "빈 지도": "표시할 AP 없음",
        }.get(resolved_mode, "")
        parts.append(f"AP {count:,}건 → **{resolved_mode}** 자동 선택 ({reason})")
    else:
        parts.append(f"AP {count:,}건 → **{resolved_mode}** 수동 선택")

    if count > 0 and total_count > 0:
        ratio = count / total_count * 100
        parts.append(f"전국 대비 {ratio:.1f}%")

    if display_count is not None and display_count < count:
        parts.append(
            f"전국 분포를 유지하며 {display_count:,}건 표시 (전체 {count:,}건)"
        )

    if selected_sigungu and len(selected_sigungu) == 1:
        parts.append(f"**{selected_sigungu[0]}** 중심으로 확대됨 (zoom {view_state.zoom:.1f})")
    elif count > 0:
        parts.append(f"zoom {view_state.zoom:.1f}")

    return " · ".join(parts)


def build_map(
    filtered: pd.DataFrame,
    user_mode: str,
) -> tuple[pdk.Deck, dict]:
    resolved_mode = resolve_map_mode(filtered, user_mode)
    map_style = get_map_style()
    tooltip = {
        "html": "<b>{ap_name}</b><br/>{address}<br/>{sido} {sigungu}",
        "style": {"color": "white"},
    }

    if filtered.empty or resolved_mode == "빈 지도":
        view_state = pdk.ViewState(**KOREA_CENTER, pitch=0)
        return (
            pdk.Deck(
                map_style=map_style,
                initial_view_state=view_state,
                layers=[],
            ),
            {
                "resolved_mode": resolved_mode,
                "view_state": view_state,
                "display_count": 0,
            },
        )

    map_data = to_map_data(filtered)
    view_state = compute_view_state(filtered, resolved_mode, map_data)
    params = compute_layer_params(filtered, resolved_mode, view_state.zoom, map_data)
    display_count = len(map_data)

    if resolved_mode == "히트맵":
        layer = pdk.Layer(
            "HeatmapLayer",
            data=map_data,
            get_position="[lon, lat]",
            aggregation="MEAN",
            radius_pixels=params["radius_pixels"],
            intensity=params["intensity"],
            threshold=params["threshold"],
        )
    elif resolved_mode == "육각 집계":
        layer = pdk.Layer(
            "HexagonLayer",
            data=map_data,
            get_position="[lon, lat]",
            radius=params["radius"],
            elevation_scale=params["elevation_scale"],
            pickable=True,
            extruded=True,
            coverage=0.8,
        )
    else:
        if params["show_all"]:
            scatter_data = map_data
        else:
            scatter_data = spatial_sample(map_data)
            display_count = len(scatter_data)

        layer = pdk.Layer(
            "ScatterplotLayer",
            data=scatter_data,
            get_position="[lon, lat]",
            get_fill_color=[0, 128, 255, 160],
            get_radius=params["radius"],
            pickable=True,
        )

    deck = pdk.Deck(
        map_style=map_style,
        initial_view_state=view_state,
        layers=[layer],
        tooltip=tooltip,
    )
    return (
        deck,
        {
            "resolved_mode": resolved_mode,
            "view_state": view_state,
            "display_count": display_count,
        },
    )


def render_kpi(df: pd.DataFrame, filtered: pd.DataFrame) -> None:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("전체 AP 수", f"{len(df):,}")
    col2.metric("시도 수", df["시도"].nunique())
    col3.metric("시군구 수", df["시군구"].dropna().nunique())
    col4.metric("필터 적용 AP 수", f"{len(filtered):,}")


def render_charts(df: pd.DataFrame, filtered: pd.DataFrame, sido: str) -> None:
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("시군구별 AP 수 (Top 15)")
        if filtered.empty:
            st.info("표시할 데이터가 없습니다.")
        else:
            sigungu_counts = (
                filtered["시군구"]
                .fillna("미분류")
                .value_counts()
                .head(15)
                .sort_values()
                .reset_index()
            )
            sigungu_counts.columns = ["시군구", "AP 수"]
            fig_bar = px.bar(
                sigungu_counts,
                x="AP 수",
                y="시군구",
                orientation="h",
                text="AP 수",
                color="AP 수",
                color_continuous_scale="Blues",
            )
            fig_bar.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_bar.update_layout(
                showlegend=False,
                coloraxis_showscale=False,
                height=450,
                margin={"l": 20, "r": 20, "t": 20, "b": 20},
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        st.subheader("시도별 AP 비율")
        if sido != "전체":
            st.caption(f"현재 '{sido}' 필터가 적용되어 전체 시도 비교는 숨겨집니다.")
            pie_source = filtered
            pie_title = f"{sido} 시군구 비율"
            pie_col = "시군구"
        else:
            pie_source = df
            pie_title = "전국 시도별 비율"
            pie_col = "시도"

        if pie_source.empty:
            st.info("표시할 데이터가 없습니다.")
        else:
            pie_counts = (
                pie_source[pie_col]
                .fillna("미분류")
                .value_counts()
                .reset_index()
            )
            pie_counts.columns = [pie_col, "AP 수"]
            fig_pie = px.pie(
                pie_counts,
                names=pie_col,
                values="AP 수",
                hole=0.4,
                title=pie_title,
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            fig_pie.update_layout(height=450, margin={"l": 20, "r": 20, "t": 40, "b": 20})
            st.plotly_chart(fig_pie, use_container_width=True)


def main() -> None:
    st.set_page_config(
        page_title="공공와이파이 AP 지도 대시보드",
        page_icon="📡",
        layout="wide",
    )

    st.title("공공와이파이 AP 지도 대시보드")
    st.caption("전국 공공와이파이 설치 현황을 지도 중심으로 탐색합니다.")

    if not CSV_PATH.exists():
        st.error(f"데이터 파일을 찾을 수 없습니다: {CSV_PATH.name}")
        st.stop()

    df = load_data()

    with st.sidebar:
        st.header("필터")
        sido_options = ["전체"] + sorted(df["시도"].dropna().unique().tolist())
        selected_sido = st.selectbox("시도", sido_options)

        if selected_sido == "전체":
            sigungu_source = df
        else:
            sigungu_source = df[df["시도"] == selected_sido]

        sigungu_options = sorted(sigungu_source["시군구"].dropna().unique().tolist())
        selected_sigungu = st.multiselect("시군구", sigungu_options)

        map_mode = st.radio(
            "지도 표시 모드",
            MAP_MODE_OPTIONS,
            index=0,
        )
        search_query = st.text_input("AP명 / 주소 검색")

        st.divider()
        st.markdown("**데이터 요약**")
        st.write(f"- 원본 파일: `{CSV_PATH.name}`")
        st.write(f"- 유효 AP: {len(df):,}건")

    filtered = apply_filters(df, selected_sido, selected_sigungu, search_query)

    render_kpi(df, filtered)

    st.subheader("AP 위치 지도")
    deck, map_info = build_map(filtered, map_mode)
    caption = build_map_caption(
        filtered=filtered,
        total_count=len(df),
        user_mode=map_mode,
        resolved_mode=map_info["resolved_mode"],
        view_state=map_info["view_state"],
        display_count=map_info["display_count"],
        selected_sigungu=selected_sigungu,
    )
    st.caption(caption)
    st.pydeck_chart(deck, use_container_width=True)

    render_charts(df, filtered, selected_sido)


if __name__ == "__main__":
    main()
