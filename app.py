# -*- coding: utf-8 -*-
"""
ai2-quant — 퀀트킹 데이터 분석 앱
================================
퀀트킹(QuantKing)에서 export한 전체 종목 CSV를 업로드하면
핵심 8개 지표 + 보조 지표로 종목을 스크리닝/발굴한다.
선택적으로 ai2 consensus CSV를 함께 올리면 2027E/2028E 연간
컨센서스와 괴리율까지 결합해 본다.

⚠️ 데이터는 세션 메모리에서만 처리하며 디스크/git에 저장하지 않는다.
   퀀트킹 자료의 상업적 활용·재배포는 약관 위반이므로 개인 분석 용도로만 사용.
"""
import io
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ai2-quant | 퀀트킹 분석", page_icon="📊", layout="wide")

# ============================================================
# 퀀트킹 CSV 컬럼 매핑 (원본 한글 헤더 → 내부 표준 키)
# ============================================================
QK_MAP = {
    '코드': 'code', '회사명': 'name', '시장구분': 'market',
    '업종대': 'sector', '업종소': 'sector_sub',
    '주가(원)': 'price', '시가총액(억)': 'mcap',
    # ── 추천 핵심 8개 ──
    'EPS': 'EPS',
    'FCF': 'FCF',
    'ROIC (%)': 'ROIC',
    'F스코어 점수 (9점만점)': 'Fscore',
    '이자보상배율': 'interest_cov',
    '연간 주식수 증가율 (%)': 'share_growth',
    '6개월 수급(%)': 'supply_6m',
    '퀀트점수': 'quant_score',
    # ── 보조 (수익성·안정성·밸류·성장) ──
    '부채 비율 (%)': 'debt_ratio',
    'ROE (%)': 'ROE',
    'OPM (%)': 'OPM',
    'GP/A (%)': 'GPA',
    'PER': 'PER', 'PBR': 'PBR', 'PSR': 'PSR', 'PEG': 'PEG',
    'EV /EBITDA': 'EV_EBITDA',
    '매출액 연환산 YOY': 'rev_yoy',
    '영업이익 연환산 YOY': 'op_yoy',
    'EPS 연환산 YOY': 'eps_yoy',
    '거래대금 (5일평균 억)': 'turnover_5d',
    '연간 배당률 (%)': 'dividend',
    # 퀀트킹 자체 세부 점수 / 포트 순위
    '성장점수': 'growth_score', '수익점수': 'profit_score',
    '안정점수': 'stable_score', '벨류점수': 'value_score',
    '마법공식 상위50등': 'magic_rank',
    '고속성장 상위50등': 'growth_rank',
    '슈퍼퀀트 상위50등': 'super_rank',
    # 제외 플래그
    '적자기업 =1': 'is_deficit', '지주사 =1': 'is_holding',
    '금융 =1': 'is_finance', '스팩 =1': 'is_spac',
    '리츠 =1': 'is_reit', '관리종목 =1': 'is_admin',
}

NUM_KEYS = [v for v in QK_MAP.values() if v not in ('code', 'name', 'market', 'sector', 'sector_sub')]

# 통합 스코어용: (키, 가중치, 방향). 방향 +1=클수록 좋음, -1=작을수록 좋음
SCORE_DIMS = {
    '수익성': [('ROIC', 1, +1), ('ROE', 1, +1), ('OPM', 1, +1), ('GPA', 1, +1)],
    '성장성': [('rev_yoy', 1, +1), ('op_yoy', 1, +1), ('eps_yoy', 1, +1)],
    '안정성': [('Fscore', 1, +1), ('interest_cov', 1, +1), ('debt_ratio', 1, -1)],
    '밸류':   [('PER', 1, -1), ('PBR', 1, -1), ('PSR', 1, -1)],
    '수급':   [('supply_6m', 1, +1)],
}
DIM_WEIGHT = {'수익성': 0.25, '성장성': 0.25, '안정성': 0.20, '밸류': 0.15, '수급': 0.15}


# ============================================================
# 데이터 로딩 / 정규화
# ============================================================
def _read_csv_any(uploaded):
    raw = uploaded.getvalue()
    for enc in ('utf-8-sig', 'cp949', 'utf-8'):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, dtype=str)
        except Exception:
            continue
    return None


def _to_num(s):
    return pd.to_numeric(
        s.astype(str).str.replace(',', '', regex=False).str.strip(),
        errors='coerce'
    )


@st.cache_data(show_spinner=False)
def load_quantking(raw_bytes):
    df0 = None
    for enc in ('utf-8-sig', 'cp949', 'utf-8'):
        try:
            df0 = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc, dtype=str)
            break
        except Exception:
            continue
    if df0 is None:
        return None
    df0 = df0.rename(columns={k: v for k, v in QK_MAP.items() if k in df0.columns})
    keep = [v for v in QK_MAP.values() if v in df0.columns]
    df = df0[keep].copy()
    # 코드 정규화: 'A005930' → '005930'
    df['code6'] = df['code'].astype(str).str.replace(r'^A', '', regex=True).str.zfill(6)
    # 수치 변환
    for k in NUM_KEYS:
        if k in df.columns:
            df[k] = _to_num(df[k])
    # 종목명 결측 행 제거
    df = df[df['name'].notna() & (df['name'].astype(str).str.strip() != '')].reset_index(drop=True)
    return df


@st.cache_data(show_spinner=False)
def load_ai2(raw_bytes):
    """ai2 consensus_data.csv → 27E/28E 컨센서스만 추출."""
    df0 = None
    for enc in ('utf-8-sig', 'cp949', 'utf-8'):
        try:
            df0 = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc, dtype=str)
            break
        except Exception:
            continue
    if df0 is None or '종목코드' not in df0.columns:
        return None
    want = ['종목코드', '매출액_2027', '매출액_2028', '영업이익_2027', '영업이익_2028',
            '영업이익_성장률_2027', '영업이익_성장률_2028', '시가총액']
    have = [c for c in want if c in df0.columns]
    df = df0[have].copy()
    df['code6'] = df['종목코드'].astype(str).str.zfill(6)
    for c in have:
        if c != '종목코드':
            df[c] = _to_num(df[c])
    df = df.rename(columns={
        '매출액_2027': 'rev_2027', '매출액_2028': 'rev_2028',
        '영업이익_2027': 'op_2027', '영업이익_2028': 'op_2028',
        '영업이익_성장률_2027': 'opg_2027', '영업이익_성장률_2028': 'opg_2028',
        '시가총액': 'ai2_mcap',
    })
    return df.drop(columns=['종목코드'])


def attach_fair_value(df):
    """ai2 결합 시: 업종별 2028E 영업이익 멀티플 중앙값으로 적정시총·괴리율 계산.
    (퀀트킹 시총 ÷ 28E 영업이익 = 멀티플, 업종 중앙값 n>=5, 본인 제외)."""
    if 'op_2028' not in df.columns:
        return df
    mc = pd.to_numeric(df['mcap'], errors='coerce')
    op28 = pd.to_numeric(df['op_2028'], errors='coerce')
    df['mult_28'] = np.where((op28 > 0) & (mc > 0), mc / op28, np.nan)
    g = df.groupby('sector')['mult_28']
    med = g.transform('median')
    n = g.transform(lambda s: s.notna().sum())
    df['sector_mult_28'] = np.where(n >= 5, med, np.nan)
    df['fair_mcap_28'] = df['sector_mult_28'] * op28
    df['gap_28'] = np.where(
        pd.notna(df['fair_mcap_28']) & (mc > 0),
        (df['fair_mcap_28'] / mc - 1) * 100, np.nan
    )
    return df


def compute_score(df):
    """5개 차원 백분위 가중합 → 통합스코어(0~100)."""
    out = df.copy()
    dim_scores = {}
    for dim, items in SCORE_DIMS.items():
        parts = []
        for key, w, direction in items:
            if key not in out.columns:
                continue
            s = pd.to_numeric(out[key], errors='coerce')
            if s.notna().sum() == 0:
                continue
            pct = s.rank(pct=True) * 100
            if direction < 0:
                pct = 100 - pct
            parts.append(pct * w)
        if parts:
            dim_scores[dim] = pd.concat(parts, axis=1).mean(axis=1)
        else:
            dim_scores[dim] = pd.Series(np.nan, index=out.index)
        out[f'score_{dim}'] = dim_scores[dim]
    total = pd.Series(0.0, index=out.index)
    wsum = pd.Series(0.0, index=out.index)
    for dim, w in DIM_WEIGHT.items():
        sc = dim_scores[dim]
        m = sc.notna()
        total[m] += sc[m] * w
        wsum[m] += w
    out['통합스코어'] = np.where(wsum > 0, total / wsum, np.nan)
    return out


# ============================================================
# 표시 헬퍼
# ============================================================
def fmt_mcap(v):
    if pd.isna(v):
        return '-'
    v = float(v)
    if abs(v) >= 10000:
        jo = int(v // 10000)
        eok = int(round(v - jo * 10000))
        return f'{jo:,}조' if eok == 0 else f'{jo:,}조 {eok:,}억'
    return f'{v:,.0f}억'


def color_for(val, good_high=True, lo=None, hi=None):
    if pd.isna(val):
        return '#94A3B8'
    if lo is not None and hi is not None:
        if good_high:
            return '#34D399' if val >= hi else ('#F87171' if val <= lo else '#94A3B8')
        else:
            return '#34D399' if val <= lo else ('#F87171' if val >= hi else '#94A3B8')
    return '#E2E8F0'


# ============================================================
# UI
# ============================================================
st.markdown("""
<style>
.qk-card{background:#1E293B;border:1px solid #334155;border-radius:12px;padding:16px 18px;margin-bottom:12px;}
.qk-name{font-size:1.15rem;font-weight:800;color:#F1F5F9;}
.qk-code{font-family:monospace;color:#94A3B8;font-size:0.85rem;margin-left:6px;}
.qk-badge{font-size:0.7rem;padding:2px 8px;border-radius:6px;background:#0EA5E9;color:#fff;margin-left:6px;}
.qk-sector{font-size:0.75rem;color:#94A3B8;margin-left:6px;}
.qk-pill{display:inline-block;background:#0F172A;border:1px solid #334155;border-radius:8px;
         padding:5px 10px;margin:3px 4px 0 0;}
.qk-pill .lbl{font-size:0.62rem;color:#94A3B8;display:block;}
.qk-pill .val{font-size:0.92rem;font-weight:700;font-family:monospace;}
</style>
""", unsafe_allow_html=True)

st.title("📊 ai2-quant — 퀀트킹 데이터 분석")
st.caption("퀀트킹 export CSV를 올리면 핵심 8개 지표 + 보조 지표로 종목을 발굴합니다. "
           "ai2 consensus CSV를 함께 올리면 2027E·2028E 컨센서스와 괴리율까지 결합합니다.")

with st.expander("⚠️ 데이터·법적 안내 (필독)", expanded=False):
    st.markdown(
        "- 업로드한 데이터는 **이 세션 메모리에서만** 처리되며 서버/디스크/git에 저장되지 않습니다.\n"
        "- 퀀트킹 자료는 **상업적 활용·재배포가 약관 위반**입니다. 개인 분석 용도로만 사용하세요.\n"
        "- 이 앱은 데이터를 제공하지 않으며, 사용자가 직접 올린 파일만 분석합니다."
    )

c1, c2 = st.columns(2)
with c1:
    qk_file = st.file_uploader("① 퀀트킹 종목검색순위 CSV (필수)", type=['csv'], key='qk')
with c2:
    ai2_file = st.file_uploader("② ai2 consensus_data.csv (선택 — 27E/28E 결합)", type=['csv'], key='ai2')

if qk_file is None:
    st.info("퀀트킹에서 '종목검색순위' 또는 '퀀트데이터(전체)'를 CSV로 내려받아 ①에 올려주세요.")
    st.stop()

df = load_quantking(qk_file.getvalue())
if df is None or df.empty:
    st.error("CSV를 읽지 못했습니다. 퀀트킹 export 원본인지 확인해주세요.")
    st.stop()

ai2_merged = False
if ai2_file is not None:
    ai2_df = load_ai2(ai2_file.getvalue())
    if ai2_df is not None:
        df = df.merge(ai2_df, on='code6', how='left')
        df = attach_fair_value(df)
        ai2_merged = True

df = compute_score(df)

# ── 사이드바 필터 ──
st.sidebar.header("🔎 필터")
markets = st.sidebar.multiselect("시장", ['코스피', '코스닥'], default=['코스피', '코스닥'])
exclude_flags = st.sidebar.multiselect(
    "제외", ['적자기업', '지주사', '금융', '스팩', '리츠', '관리종목'],
    default=['스팩', '관리종목'])

min_mcap = st.sidebar.number_input("최소 시가총액 (억)", value=500, step=100)
min_turnover = st.sidebar.number_input("최소 거래대금 5일평균 (억)", value=5, step=1)

st.sidebar.markdown("**재무 필터**")
fscore_min = st.sidebar.slider("F스코어 최소", 0, 9, 0)
debt_max = st.sidebar.slider("부채비율 최대 (%)", 0, 600, 600, step=10)
roic_min = st.sidebar.slider("ROIC 최소 (%)", -20, 50, -20)
use_debt = st.sidebar.checkbox("부채비율 필터 적용", value=False)
use_roic = st.sidebar.checkbox("ROIC 필터 적용", value=False)

sort_options = {
    '⭐ 통합스코어': '통합스코어',
    '👑 퀀트킹 퀀트점수': 'quant_score',
    '💰 FCF': 'FCF',
    '📈 영업이익 연환산 YOY': 'op_yoy',
    '🏆 ROIC': 'ROIC',
    '🛡️ F스코어': 'Fscore',
    '🔥 6개월 수급': 'supply_6m',
}
if ai2_merged:
    sort_options['🎯 2028E 괴리율 (저평가 우선)'] = 'gap_28'
sort_label = st.sidebar.selectbox("정렬 기준", list(sort_options.keys()), index=0)
sort_col = sort_options[sort_label]

# ── 필터 적용 ──
f = df.copy()
if markets and 'market' in f.columns:
    f = f[f['market'].isin(markets)]
flag_map = {'적자기업': 'is_deficit', '지주사': 'is_holding', '금융': 'is_finance',
            '스팩': 'is_spac', '리츠': 'is_reit', '관리종목': 'is_admin'}
for label in exclude_flags:
    key = flag_map.get(label)
    if key and key in f.columns:
        f = f[~(pd.to_numeric(f[key], errors='coerce') == 1)]
if 'mcap' in f.columns:
    f = f[pd.to_numeric(f['mcap'], errors='coerce').fillna(0) >= min_mcap]
if 'turnover_5d' in f.columns:
    f = f[pd.to_numeric(f['turnover_5d'], errors='coerce').fillna(0) >= min_turnover]
if 'Fscore' in f.columns and fscore_min > 0:
    f = f[pd.to_numeric(f['Fscore'], errors='coerce').fillna(0) >= fscore_min]
if use_debt and 'debt_ratio' in f.columns:
    d = pd.to_numeric(f['debt_ratio'], errors='coerce')
    f = f[d.isna() | (d <= debt_max)]
if use_roic and 'ROIC' in f.columns:
    r = pd.to_numeric(f['ROIC'], errors='coerce')
    f = f[r.isna() | (r >= roic_min)]

f = f.sort_values(sort_col, ascending=(sort_col in ('PER', 'PBR', 'PSR', 'debt_ratio')),
                  na_position='last').reset_index(drop=True)

st.success(f"발굴 {len(f)}개 / 전체 {len(df)}개" + ("  ·  ai2 27E/28E 결합됨 ✅" if ai2_merged else ""))

tab1, tab2 = st.tabs(["🃏 카드뷰", "📋 데이터 테이블"])

with tab1:
    page_size = 20
    total_pages = max(1, (len(f) - 1) // page_size + 1)
    pg = st.number_input("페이지", 1, total_pages, 1, key='pg')
    sub = f.iloc[(pg - 1) * page_size: pg * page_size]
    for rank, (_, r) in enumerate(sub.iterrows(), start=(pg - 1) * page_size + 1):
        render = []

        def pill(lbl, val, color='#E2E8F0'):
            return (f'<div class="qk-pill"><span class="lbl">{lbl}</span>'
                    f'<span class="val" style="color:{color};">{val}</span></div>')

        def num(v, suf='', dec=1):
            return f'{v:,.{dec}f}{suf}' if pd.notna(v) else '-'

        market = r.get('market', '')
        badge = '#0EA5E9' if market == '코스피' else '#8B5CF6'
        score = r.get('통합스코어', np.nan)
        qscore = r.get('quant_score', np.nan)

        pills = ''
        pills += pill('통합스코어', num(score, '', 0), '#FBBF24')
        pills += pill('퀀트점수', num(qscore, '', 0), '#FBBF24')
        pills += pill('ROIC', num(r.get('ROIC'), '%'), color_for(r.get('ROIC'), True, 5, 15))
        pills += pill('ROE', num(r.get('ROE'), '%'), color_for(r.get('ROE'), True, 5, 15))
        pills += pill('OPM', num(r.get('OPM'), '%'))
        pills += pill('F스코어', num(r.get('Fscore'), '/9', 0), color_for(r.get('Fscore'), True, 4, 7))
        pills += pill('부채비율', num(r.get('debt_ratio'), '%', 0), color_for(r.get('debt_ratio'), False, 100, 200))
        pills += pill('이자보상', num(r.get('interest_cov'), '배'), color_for(r.get('interest_cov'), True, 1, 5))
        pills += pill('FCF', fmt_mcap(r.get('FCF')))
        pills += pill('EPS', num(r.get('EPS'), '원', 0))
        pills += pill('PER', num(r.get('PER')), color_for(r.get('PER'), False, 10, 30))
        pills += pill('PBR', num(r.get('PBR'), '', 2))
        pills += pill('매출YOY', num(r.get('rev_yoy'), '%'), color_for(r.get('rev_yoy'), True, 0, 20))
        pills += pill('영업익YOY', num(r.get('op_yoy'), '%'), color_for(r.get('op_yoy'), True, 0, 30))
        pills += pill('주식수증감', num(r.get('share_growth'), '%'), color_for(r.get('share_growth'), False, 0, 5))
        pills += pill('6M수급', num(r.get('supply_6m'), '%'), color_for(r.get('supply_6m'), True, -2, 2))

        if ai2_merged:
            op28 = r.get('op_2028', np.nan)
            gap = r.get('gap_28', np.nan)
            mult = r.get('sector_mult_28', np.nan)
            if pd.notna(op28):
                pills += pill("영업익'28E", fmt_mcap(op28), '#A5F3FC')
            if pd.notna(gap):
                gc = '#34D399' if gap >= 0 else '#F87171'
                tag = f" @{mult:.1f}x" if pd.notna(mult) else ''
                pills += pill("괴리율'28E", f'{gap:+.1f}%{tag}', gc)

        magic = r.get('magic_rank', np.nan)
        growth = r.get('growth_rank', np.nan)
        tags = ''
        if pd.notna(magic) and magic > 0:
            tags += f'<span class="qk-badge" style="background:#16A34A;">마법공식 {int(magic)}위</span>'
        if pd.notna(growth) and growth > 0:
            tags += f'<span class="qk-badge" style="background:#DB2777;">고속성장 {int(growth)}위</span>'

        st.markdown(
            f'<div class="qk-card">'
            f'<div><span style="color:#64748B;font-family:monospace;">#{rank}</span> '
            f'<span class="qk-name">{r.get("name","")}</span>'
            f'<span class="qk-code">{r.get("code6","")}</span>'
            f'<span class="qk-badge" style="background:{badge};">{market}</span>'
            f'<span class="qk-sector">{r.get("sector","")}</span>{tags}</div>'
            f'<div style="margin-top:4px;color:#CBD5E1;font-family:monospace;font-size:0.9rem;">'
            f'{int(r.get("price",0)):,}원 · 시총 {fmt_mcap(r.get("mcap"))} · '
            f'거래대금 {num(r.get("turnover_5d"),"억",0)}</div>'
            f'<div style="margin-top:6px;">{pills}</div>'
            f'</div>', unsafe_allow_html=True)

with tab2:
    show_cols = ['code6', 'name', 'market', 'sector', 'price', 'mcap', '통합스코어',
                 'quant_score', 'ROIC', 'ROE', 'OPM', 'Fscore', 'debt_ratio',
                 'interest_cov', 'FCF', 'EPS', 'PER', 'PBR', 'PSR',
                 'rev_yoy', 'op_yoy', 'eps_yoy', 'share_growth', 'supply_6m',
                 'magic_rank', 'growth_rank']
    if ai2_merged:
        show_cols += ['op_2028', 'sector_mult_28', 'fair_mcap_28', 'gap_28']
    show_cols = [c for c in show_cols if c in f.columns]
    rename = {
        'code6': '코드', 'name': '종목명', 'market': '시장', 'sector': '업종',
        'price': '주가', 'mcap': '시총(억)', 'quant_score': '퀀트점수',
        'debt_ratio': '부채비율', 'interest_cov': '이자보상',
        'rev_yoy': '매출YOY', 'op_yoy': '영업익YOY', 'eps_yoy': 'EPS_YOY',
        'share_growth': '주식수증감', 'supply_6m': '6M수급',
        'magic_rank': '마법공식순위', 'growth_rank': '고속성장순위',
        'op_2028': "영업익'28E", 'sector_mult_28': "업종멀티플'28E",
        'fair_mcap_28': "적정시총'28E", 'gap_28': "괴리율'28E",
    }
    st.dataframe(f[show_cols].rename(columns=rename), use_container_width=True, height=620)
    csv_buf = f[show_cols].rename(columns=rename).to_csv(index=False).encode('utf-8-sig')
    st.download_button("📥 필터 결과 CSV 다운로드", csv_buf,
                       file_name="ai2quant_result.csv", mime="text/csv")
