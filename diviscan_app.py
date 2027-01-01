import io
import csv
import math
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="DiviScan — Internationell Utdelningsscreener & Avanza-analys",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Färdiga startlistor med internationella tickers (hämtar live-data från Yahoo)
# ---------------------------------------------------------
PRESET_LISTS = {
    "US Dividend Aristocrats (Urval 25 st)": [
        "JNJ", "PG", "KO", "PEP", "MCD", "WMT", "CVX", "XOM", "ABBV", "ABT",
        "MMM", "CAT", "CL", "ED", "EMR", "GPC", "ITW", "KMB", "LOW", "NEE",
        "O", "PPG", "SHW", "SYY", "TGT"
    ],
    "Månadsutdelare (REITs & BDCs)": [
        "O", "MAIN", "STAG", "ADC", "EPR", "LTC", "SLG", "GAIN", "GLAD", "HRZN",
        "AGNC", "PSEC", "SJT", "SBR", "CRT"
    ],
    "Globala Utdelningsjättar (Europa, Kanada, Asien)": [
        "NESN.SW", "ROG.SW", "NOVN.SW", "MC.PA", "TTE.PA", "SAN.PA", "ALV.DE",
        "SIE.DE", "DTE.DE", "SAP.DE", "ULVR.L", "AZN.L", "HSBA.L", "BATS.L",
        "ASML.AS", "NOVO-B.CO", "RY.TO", "TD.TO", "ENB.TO", "BCE.TO"
    ],
    "Tech & Utdelningstillväxt (US)": [
        "MSFT", "AAPL", "AVGO", "TXN", "QCOM", "CSCO", "IBM", "INTU", "V", "MA",
        "HD", "COST", "UNH", "JPM", "BLK"
    ],
}

# ---------------------------------------------------------
# Hjälpfunktioner: Svensk CSV-parsing (Avanza)
# ---------------------------------------------------------
def parse_sv_number(val) -> float:
    """Konverterar svenska talformat som '13 856,19' eller '13856,19' till float."""
    if pd.isna(val):
        return 0.0
    if isinstance(val, (int, float, np.number)):
        return float(val)
    s = str(val).strip()
    if s in ("", "-", "–", "N/A", "nan", "None"):
        return 0.0
    # Ta bort mellanslag, non-breaking space och valutasymboler
    s = s.replace("\u00a0", "").replace(" ", "").replace("SEK", "").replace("kr", "").replace("%", "")
    # Hantera både komma och punkt
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return 0.0


def guess_yahoo_ticker(kortnamn: str, gav_sek: float, gav_orig: float, valuta: str = "") -> str:
    """Gissar Yahoo Finance-ticker utifrån Avanzas Kortnamn och valuta/GAV."""
    if not isinstance(kortnamn, str) or not kortnamn.strip():
        return ""
    t = kortnamn.strip().upper()
    valuta = str(valuta).strip().upper() if pd.notna(valuta) else ""

    # Om GAV (SEK) och GAV är identiska (>0) handlas aktien sannolikt i SEK på Stockholmsbörsen
    is_sek = False
    if valuta == "SEK":
        is_sek = True
    elif gav_sek > 0 and gav_orig > 0 and abs(gav_sek - gav_orig) / max(gav_sek, 1e-9) < 0.01:
        is_sek = True

    if is_sek:
        # Avanza använder mellanslag för aktieslag, t.ex. "VOLV B" -> "VOLV-B.ST"
        return t.replace(" ", "-") + ".ST"

    # Valutabaserade suffix om kolumnen Valuta finns i CSV:n
    suffix_map = {
        "NOK": ".OL",
        "DKK": ".CO",
        "CAD": ".TO",
        "GBP": ".L",
        "CHF": ".SW",
    }
    if valuta in suffix_map:
        return t.replace(" ", "-") + suffix_map[valuta]

    # Standard (oftast USA, t.ex. MMM, AAPL, O)
    return t.replace(" ", "-")


def parse_avanza_csv(uploaded_file) -> pd.DataFrame:
    """Läser in Avanzas innehavs-CSV och returnerar en städad DataFrame."""
    raw_bytes = uploaded_file.getvalue()
    text = None
    for enc in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError("Kunde inte läsa filens teckenkodning.")

    # Detektera avgränsare (Avanza använder oftast semikolon ';')
    sample = text[:2048]
    delimiter = ";"
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=";,	")
        delimiter = dialect.delimiter
    except csv.Error:
        if sample.count(";") >= sample.count(","):
            delimiter = ";"
        elif sample.count("	") > sample.count(","):
            delimiter = "	"
        else:
            delimiter = ","

    df = pd.read_csv(io.StringIO(text), sep=delimiter, dtype=str)
    df.columns = [c.strip() for c in df.columns]

    # Identifiera kolumner flexibelt (matchar Avanzas format: Namn, Kortnamn, Volym, Marknadsvärde, GAV (SEK), GAV)
    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl in ("namn", "värdepapper", "bolag") and "namn" not in col_map:
            col_map["namn"] = c
        elif cl in ("kortnamn", "ticker", "symbol") and "kortnamn" not in col_map:
            col_map["kortnamn"] = c
        elif cl in ("volym", "antal", "qty") and "volym" not in col_map:
            col_map["volym"] = c
        elif "marknadsvärde" in cl and "marknadsvarde" not in col_map:
            col_map["marknadsvarde"] = c
        elif cl in ("gav (sek)", "gav sek") and "gav_sek" not in col_map:
            col_map["gav_sek"] = c
        elif cl == "gav" and "gav" not in col_map:
            col_map["gav"] = c
        elif cl in ("valuta", "currency") and "valuta" not in col_map:
            col_map["valuta"] = c
        elif cl == "isin" and "isin" not in col_map:
            col_map["isin"] = c

    if "namn" not in col_map or "marknadsvarde" not in col_map:
        raise ValueError(
            f"Hittade inte förväntade Avanza-kolumner (Namn, Marknadsvärde). "
            f"Hittade kolumner: {', '.join(df.columns)}"
        )

    rows = []
    for _, row in df.iterrows():
        namn = str(row.get(col_map["namn"], "")).strip()
        if not namn or namn.lower() in ("nan", "totalt", "summa", "total"):
            continue

        kortnamn = str(row.get(col_map.get("kortnamn", ""), "")).strip()
        if kortnamn.lower() == "nan":
            kortnamn = ""

        volym = parse_sv_number(row.get(col_map.get("volym", ""), 0))
        # VIKTIGT: Marknadsvärde i Avanzas CSV är redan totalvärdet i SEK för innehavet (inte styckpris)
        marknadsvarde = parse_sv_number(row.get(col_map["marknadsvarde"], 0))
        gav_sek = parse_sv_number(row.get(col_map.get("gav_sek", ""), 0))
        gav_orig = parse_sv_number(row.get(col_map.get("gav", ""), 0))
        valuta = str(row.get(col_map.get("valuta", ""), "")).strip()
        if valuta.lower() == "nan":
            valuta = ""

        if marknadsvarde == 0 and volym == 0:
            continue

        anskaffningsvarde = volym * gav_sek if (volym > 0 and gav_sek > 0) else 0.0
        resultat_sek = marknadsvarde - anskaffningsvarde if anskaffningsvarde > 0 else np.nan
        resultat_pct = (resultat_sek / anskaffningsvarde * 100.0) if anskaffningsvarde > 0 else np.nan
        yahoo_ticker = guess_yahoo_ticker(kortnamn, gav_sek, gav_orig, valuta)

        rows.append({
            "Namn": namn,
            "Kortnamn": kortnamn,
            "Yahoo Ticker": yahoo_ticker,
            "Volym": volym,
            "Marknadsvärde (SEK)": marknadsvarde,
            "GAV (SEK)": gav_sek,
            "GAV (lokal)": gav_orig,
            "Anskaffningsvärde (SEK)": anskaffningsvarde,
            "Utveckling (SEK)": resultat_sek,
            "Utveckling (%)": resultat_pct,
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        total_val = out["Marknadsvärde (SEK)"].sum()
        out["Portföljandel (%)"] = (out["Marknadsvärde (SEK)"] / total_val * 100.0) if total_val > 0 else 0.0
    return out


# ---------------------------------------------------------
# Yahoo Finance: Hämtning & beräkning av alla nyckeltal
# ---------------------------------------------------------
def calc_return(close_series: pd.Series, days_back: int) -> float:
    """Beräknar procentuell kursutveckling över angivet antal kalenderdagar."""
    if close_series is None or close_series.empty:
        return np.nan
    s = close_series.dropna()
    if len(s) < 2:
        return np.nan
    end_date = s.index[-1]
    target_date = end_date - pd.Timedelta(days=days_back)
    # Tillåt att historiken börjar max 15 dagar efter target_date för kortare perioder, 45 dagar för längre
    tolerance = 15 if days_back <= 185 else 45
    if s.index[0] > target_date + pd.Timedelta(days=tolerance):
        return np.nan
    past = s[s.index <= target_date]
    if past.empty:
        start_price = s.iloc[0]
    else:
        start_price = past.iloc[-1]
    end_price = s.iloc[-1]
    if start_price <= 0:
        return np.nan
    return (end_price / start_price - 1.0) * 100.0


def calc_dividend_metrics(dividends: pd.Series) -> dict:
    """Räknar ut frekvens, 3Y/5Y CAGR och antal år i rad med höjd utdelning."""
    result = {
        "Frekvens": "Ingen",
        "3Y Growth (%)": np.nan,
        "5Y Growth (%)": np.nan,
        "Utdelningsår (höjd)": 0,
        "Årlig historik": pd.Series(dtype=float),
    }
    if dividends is None or dividends.empty:
        return result

    divs = dividends[dividends > 0].copy()
    if divs.empty:
        return result

    # Ta bort tidszon för enkel hantering
    if divs.index.tz is not None:
        divs.index = divs.index.tz_localize(None)

    now = pd.Timestamp.now()
    last_365 = divs[divs.index >= (now - pd.Timedelta(days=375))]
    n_recent = len(last_365)
    if n_recent >= 10:
        result["Frekvens"] = "Månadsvis"
    elif n_recent >= 3:
        result["Frekvens"] = "Kvartalsvis"
    elif n_recent == 2:
        result["Frekvens"] = "Halvårsvis"
    elif n_recent == 1:
        result["Frekvens"] = "Årsvis"
    else:
        # Kontrollera senaste 2 åren ifall utdelningen nyligen pausats/betalas årsvis
        last_2y = divs[divs.index >= (now - pd.Timedelta(days=730))]
        if len(last_2y) >= 1:
            result["Frekvens"] = "Årsvis"

    # Summera per kalenderår (exkludera innevarande ofullständiga år för CAGR och streak)
    annual = divs.groupby(divs.index.year).sum().sort_index()
    result["Årlig historik"] = annual

    current_year = now.year
    completed = annual[annual.index < current_year]
    if completed.empty:
        return result

    last_full_year = completed.index[-1]
    last_val = completed.loc[last_full_year]

    # 3Y CAGR
    y3 = last_full_year - 3
    if y3 in completed.index and completed.loc[y3] > 0 and last_val > 0:
        result["3Y Growth (%)"] = ((last_val / completed.loc[y3]) ** (1 / 3) - 1) * 100.0

    # 5Y CAGR
    y5 = last_full_year - 5
    if y5 in completed.index and completed.loc[y5] > 0 and last_val > 0:
        result["5Y Growth (%)"] = ((last_val / completed.loc[y5]) ** (1 / 5) - 1) * 100.0

    # Antal sammanhängande år med höjd (eller bibehållen inom 0,1% avrundning) utdelning
    years_sorted = sorted(completed.index.tolist(), reverse=True)
    streak = 0
    for i in range(len(years_sorted) - 1):
        y_curr = years_sorted[i]
        y_prev = years_sorted[i + 1]
        if y_curr - y_prev != 1:
            break
        if completed.loc[y_curr] > completed.loc[y_prev] * 1.0001:
            streak += 1
        else:
            break
    result["Utdelningsår (höjd)"] = streak
    return result


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_stock_data(ticker: str) -> dict | None:
    """Hämtar nyckeltal, utdelningshistorik och 10-års kursutveckling från Yahoo Finance."""
    ticker = ticker.strip().upper()
    if not ticker:
        return None
    try:
        t = yf.Ticker(ticker)
        info = t.info or {}
        if not info or (info.get("regularMarketPrice") is None and info.get("currentPrice") is None and info.get("previousClose") is None):
            # Försök hämta historik som backup
            hist = t.history(period="10y", auto_adjust=True)
            if hist.empty:
                return None
        else:
            hist = t.history(period="10y", auto_adjust=True)

        close = hist["Close"] if not hist.empty and "Close" in hist.columns else pd.Series(dtype=float)
        divs = t.dividends

        price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")
        if price is None and not close.empty:
            price = float(close.iloc[-1])

        # DA (Trailing) och FWD (Forward)
        # yfinance returnerar ibland dividendYield i procent (t.ex. 3.15) eller decimal (0.0315) beroende på version
        raw_fwd = info.get("dividendYield")
        raw_trail = info.get("trailingAnnualDividendYield")

        def normalize_yield(val, rate, px):
            if val is not None and not pd.isna(val):
                v = float(val)
                # Om värdet > 0.50 antar vi att yfinance redan gav det i procent (t.ex. 3.25)
                # förutom extrema fall, så vi korskollar mot rate/px om möjligt
                if rate and px and px > 0:
                    calc = (rate / px) * 100.0
                    if abs(v - calc) < abs(v * 100.0 - calc):
                        return v
                    return v * 100.0
                return v if v > 0.4 else v * 100.0
            if rate and px and px > 0:
                return (float(rate) / float(px)) * 100.0
            return np.nan

        fwd_rate = info.get("dividendRate")
        trail_rate = info.get("trailingAnnualDividendRate")
        da_pct = normalize_yield(raw_trail, trail_rate, price)
        fwd_pct = normalize_yield(raw_fwd, fwd_rate, price)
        if pd.isna(da_pct) and not pd.isna(fwd_pct):
            da_pct = fwd_pct

        payout = info.get("payoutRatio")
        payout_pct = float(payout) * 100.0 if (payout is not None and not pd.isna(payout)) else np.nan

        pe = info.get("trailingPE")
        fwd_pe = info.get("forwardPE")

        div_metrics = calc_dividend_metrics(divs)

        # Kursutveckling
        if not close.empty and close.index.tz is not None:
            close.index = close.index.tz_localize(None)

        return {
            "Ticker": ticker,
            "Bolag": info.get("shortName") or info.get("longName") or ticker,
            "Sektor": info.get("sector") or "Okänd",
            "Bransch": info.get("industry") or "Okänd",
            "Land": info.get("country") or "Okänt",
            "Valuta": info.get("currency") or "",
            "Kurs": float(price) if price is not None else np.nan,
            "DA (%)": round(da_pct, 2) if not pd.isna(da_pct) else np.nan,
            "FWD (%)": round(fwd_pct, 2) if not pd.isna(fwd_pct) else np.nan,
            "Payout Ratio (%)": round(payout_pct, 1) if not pd.isna(payout_pct) else np.nan,
            "3Y Growth (%)": round(div_metrics["3Y Growth (%)"], 2) if not pd.isna(div_metrics["3Y Growth (%)"]) else np.nan,
            "5Y Growth (%)": round(div_metrics["5Y Growth (%)"], 2) if not pd.isna(div_metrics["5Y Growth (%)"]) else np.nan,
            "Utdelningsår": int(div_metrics["Utdelningsår (höjd)"]),
            "Frekvens": div_metrics["Frekvens"],
            "P/E": round(float(pe), 2) if (pe is not None and not pd.isna(pe)) else np.nan,
            "FWD P/E": round(float(fwd_pe), 2) if (fwd_pe is not None and not pd.isna(fwd_pe)) else np.nan,
            "1 mån (%)": round(calc_return(close, 30), 1),
            "3 mån (%)": round(calc_return(close, 91), 1),
            "6 mån (%)": round(calc_return(close, 182), 1),
            "1 år (%)": round(calc_return(close, 365), 1),
            "3 år (%)": round(calc_return(close, 365 * 3), 1),
            "5 år (%)": round(calc_return(close, 365 * 5), 1),
            "10 år (%)": round(calc_return(close, 365 * 10), 1),
            "_summary": info.get("longBusinessSummary") or "Ingen bolagsbeskrivning tillgänglig från Yahoo Finance.",
            "_website": info.get("website") or "",
            "_market_cap": info.get("marketCap"),
        }
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_charts_data(ticker: str):
    """Hämtar 10-års kursdata och årlig utdelningshistorik för detaljvyn."""
    t = yf.Ticker(ticker)
    hist = t.history(period="10y", auto_adjust=True)
    divs = t.dividends
    if not hist.empty and hist.index.tz is not None:
        hist.index = hist.index.tz_localize(None)
    if divs is not None and not divs.empty and divs.index.tz is not None:
        divs.index = divs.index.tz_localize(None)
    return hist, divs


def search_yahoo_tickers(query: str) -> list[dict]:
    """Söker efter bolag/tickers direkt hos Yahoo Finance."""
    if not query.strip():
        return []
    try:
        res = yf.Search(query.strip(), max_results=10)
        quotes = res.quotes or []
        cleaned = []
        for q in quotes:
            if q.get("symbol"):
                cleaned.append({
                    "Symbol": q.get("symbol"),
                    "Namn": q.get("shortname") or q.get("longname") or q.get("symbol"),
                    "Börs": q.get("exchDisp") or q.get("exchange") or "",
                    "Typ": q.get("quoteType") or "",
                })
        return cleaned
    except Exception:
        return []


def add_sector_medians(df: pd.DataFrame) -> pd.DataFrame:
    """Beräknar sektormedian för DA (%) och skillnad mot sektormedian."""
    if df.empty:
        return df
    df = df.copy()
    sector_med = df.groupby("Sektor")["DA (%)"].transform("median")
    df["Sektormedian DA (%)"] = sector_med.round(2)
    df["Vs Sektormedian (%-enh)"] = (df["DA (%)"] - df["Sektormedian DA (%)"]).round(2)
    return df


# ---------------------------------------------------------
# Session state
# ---------------------------------------------------------
if "screener_tickers" not in st.session_state:
    st.session_state["screener_tickers"] = []
if "screener_df" not in st.session_state:
    st.session_state["screener_df"] = pd.DataFrame()
if "portfolio_df" not in st.session_state:
    st.session_state["portfolio_df"] = pd.DataFrame()


def load_tickers_into_screener(tickers: list[str]):
    """Hämtar live-data från Yahoo Finance för nya tickers som inte redan är laddade."""
    existing = set(st.session_state["screener_df"]["Ticker"].tolist()) if not st.session_state["screener_df"].empty else set()
    to_fetch = [t.strip().upper() for t in tickers if t.strip() and t.strip().upper() not in existing]
    if not to_fetch:
        return

    progress = st.progress(0, text="Hämtar live-data från Yahoo Finance...")
    new_rows = []
    failed = []
    for i, tk in enumerate(to_fetch):
        progress.progress((i + 1) / len(to_fetch), text=f"Hämtar {tk} ({i + 1}/{len(to_fetch)})...")
        data = fetch_stock_data(tk)
        if data:
            new_rows.append(data)
        else:
            failed.append(tk)
    progress.empty()

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        if st.session_state["screener_df"].empty:
            combined = new_df
        else:
            combined = pd.concat([st.session_state["screener_df"], new_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["Ticker"], keep="last")
        st.session_state["screener_df"] = add_sector_medians(combined)
        st.session_state["screener_tickers"] = st.session_state["screener_df"]["Ticker"].tolist()

    if failed:
        st.warning(f"Kunde inte hämta data från Yahoo Finance för: {', '.join(failed)}")


# ---------------------------------------------------------
# Huvudgränssnitt
# ---------------------------------------------------------
st.title("📊 DiviScan — Internationell Utdelningsscreener")
st.caption("Live-data från Yahoo Finance (yfinance) • Skräddarsydd för internationella utdelningsbolag & Avanza CSV")

tab_screener, tab_portfolio, tab_details = st.tabs([
    "🔍 Screener (Yahoo Finance)",
    "💼 Min Avanza-portfölj (CSV)",
    "📈 Bolagsdetaljer & Grafer"
])

# =========================================================
# FLIK 1: SCREENER
# =========================================================
with tab_screener:
    st.subheader("1. Lägg till bolag eller sök på Yahoo Finance")
    c1, c2, c3 = st.columns([2, 2, 2])

    with c1:
        search_q = st.text_input("Sök bolagsnamn eller ticker (t.ex. Microsoft, Realty Income, LVMH)", key="yf_search")
        if search_q:
            matches = search_yahoo_tickers(search_q)
            if matches:
                options = [f"{m['Symbol']} — {m['Namn']} ({m['Börs']})" for m in matches]
                picked = st.multiselect("Välj bolag från sökresultatet", options)
                if st.button("Lägg till valda bolag", type="primary", key="add_search_btn"):
                    syms = [p.split(" — ")[0].strip() for p in picked]
                    load_tickers_into_screener(syms)
                    st.rerun()
            else:
                st.info("Inga träffar – testa att skriva tickern direkt i rutan till höger.")

    with c2:
        manual_tickers = st.text_input(
            "Eller klistra in tickers direkt (kommaseparerat)",
            placeholder="t.ex. JNJ, O, MAIN, ASML.AS, NESN.SW"
        )
        if st.button("Hämta tickers", key="add_manual_btn"):
            tk_list = [x.strip() for x in manual_tickers.replace(";", ",").split(",") if x.strip()]
            if tk_list:
                load_tickers_into_screener(tk_list)
                st.rerun()

    with c3:
        preset_choice = st.selectbox("Eller ladda en färdig internationell lista (live från Yahoo)", list(PRESET_LISTS.keys()))
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            if st.button("Ladda lista", key="load_preset_btn"):
                load_tickers_into_screener(PRESET_LISTS[preset_choice])
                st.rerun()
        with col_p2:
            if st.button("Rensa tabell", key="clear_screener_btn"):
                st.session_state["screener_df"] = pd.DataFrame()
                st.session_state["screener_tickers"] = []
                st.rerun()

    st.divider()

    df_s = st.session_state["screener_df"]
    if df_s.empty:
        st.info("Screenern är tom just nu. Sök efter bolag ovan, klistra in egna tickers eller ladda en internationell lista för att hämta färsk data från Yahoo Finance.")
    else:
        # Filterpanel i sidomenyn
        st.sidebar.header("🎛️ Screener-filter")
        sectors = sorted(df_s["Sektor"].dropna().unique().tolist())
        sel_sectors = st.sidebar.multiselect("Sektor", sectors, default=sectors)

        freqs = sorted(df_s["Frekvens"].dropna().unique().tolist())
        sel_freqs = st.sidebar.multiselect("Utdelningsfrekvens", freqs, default=freqs)

        min_da = st.sidebar.number_input("Min DA (%)", min_value=0.0, max_value=30.0, value=0.0, step=0.5)
        min_fwd = st.sidebar.number_input("Min FWD (%)", min_value=0.0, max_value=30.0, value=0.0, step=0.5)
        max_payout = st.sidebar.number_input("Max Payout Ratio (%)", min_value=0.0, max_value=500.0, value=200.0, step=5.0)
        min_g3 = st.sidebar.number_input("Min 3Y Growth (%)", min_value=-50.0, max_value=100.0, value=-50.0, step=1.0)
        min_g5 = st.sidebar.number_input("Min 5Y Growth (%)", min_value=-50.0, max_value=100.0, value=-50.0, step=1.0)
        min_streak = st.sidebar.number_input("Min antal år med höjd utdelning", min_value=0, max_value=70, value=0, step=1)
        max_pe = st.sidebar.number_input("Max P/E (0 = inget tak)", min_value=0.0, max_value=500.0, value=0.0, step=5.0)
        only_above_median = st.sidebar.checkbox("Endast över sektormedian (DA)", value=False)

        mask = (
            df_s["Sektor"].isin(sel_sectors)
            & df_s["Frekvens"].isin(sel_freqs)
            & (df_s["DA (%)"].fillna(-999) >= min_da)
            & (df_s["FWD (%)"].fillna(-999) >= min_fwd)
            & (df_s["Payout Ratio (%)"].fillna(0) <= max_payout)
            & (df_s["3Y Growth (%)"].fillna(-999) >= min_g3)
            & (df_s["5Y Growth (%)"].fillna(-999) >= min_g5)
            & (df_s["Utdelningsår"].fillna(0) >= min_streak)
        )
        if max_pe > 0:
            mask &= (df_s["P/E"].fillna(9999) <= max_pe)
        if only_above_median:
            mask &= (df_s["DA (%)"] >= df_s["Sektormedian DA (%)"])

        filtered = df_s[mask].copy()

        # KPI-rad
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Visade bolag", f"{len(filtered)} / {len(df_s)}")
        k2.metric("Snitt DA (%)", f"{filtered['DA (%)'].mean():.2f}%" if not filtered["DA (%)"].dropna().empty else "—")
        k3.metric("Snitt 5Y Growth", f"{filtered['5Y Growth (%)'].mean():.2f}%" if not filtered["5Y Growth (%)"].dropna().empty else "—")
        k4.metric("Median P/E", f"{filtered['P/E'].median():.1f}" if not filtered["P/E"].dropna().empty else "—")

        display_cols = [
            "Ticker", "Bolag", "Sektor", "Bransch", "Valuta", "Kurs",
            "DA (%)", "FWD (%)", "Sektormedian DA (%)", "Vs Sektormedian (%-enh)",
            "Payout Ratio (%)", "3Y Growth (%)", "5Y Growth (%)", "Utdelningsår",
            "Frekvens", "P/E",
            "1 mån (%)", "3 mån (%)", "6 mån (%)", "1 år (%)", "3 år (%)", "5 år (%)", "10 år (%)"
        ]

        st.subheader(f"2. Screening-resultat (klicka på kolumnrubrik för att sortera)")
        st.dataframe(
            filtered[display_cols],
            use_container_width=True,
            hide_index=True,
            height=540,
            column_config={
                "Kurs": st.column_config.NumberColumn(format="%.2f"),
                "DA (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "FWD (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Sektormedian DA (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Vs Sektormedian (%-enh)": st.column_config.NumberColumn(format="%+.2f"),
                "Payout Ratio (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "3Y Growth (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "5Y Growth (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "P/E": st.column_config.NumberColumn(format="%.1f"),
                "1 mån (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                "3 mån (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                "6 mån (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                "1 år (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                "3 år (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                "5 år (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                "10 år (%)": st.column_config.NumberColumn(format="%+.1f%%"),
            }
        )

        # Exportera resultat
        csv_export = filtered[display_cols].to_csv(index=False, sep=";").encode("utf-8-sig")
        st.download_button(
            "⬇️ Exportera filtrerad tabell (CSV)",
            data=csv_export,
            file_name="diviscan_screener_export.csv",
            mime="text/csv",
        )


# =========================================================
# FLIK 2: MIN AVANZA-PORTFÖLJ (CSV)
# =========================================================
with tab_portfolio:
    st.subheader("Ladda upp din Avanza innehavs-CSV")
    st.caption("Anpassad för Avanzas kolumner: Namn, Kortnamn, Volym, Marknadsvärde, GAV (SEK), GAV. Läser Marknadsvärde direkt utan dubbelräkning.")

    uploaded = st.file_uploader("Välj CSV-fil från Avanza", type=["csv", "txt"])
    if uploaded is not None:
        try:
            port_df = parse_avanza_csv(uploaded)
            st.session_state["portfolio_df"] = port_df
        except Exception as e:
            st.error(f"Kunde inte läsa CSV-filen: {e}")

    port_df = st.session_state["portfolio_df"]
    if not port_df.empty:
        total_mv = port_df["Marknadsvärde (SEK)"].sum()
        total_cost = port_df["Anskaffningsvärde (SEK)"].sum()
        total_gain = total_mv - total_cost if total_cost > 0 else np.nan
        total_gain_pct = (total_gain / total_cost * 100.0) if total_cost > 0 else np.nan

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Totalt marknadsvärde", f"{total_mv:,.0f} kr".replace(",", " "))
        p2.metric("Antal innehav", f"{len(port_df)}")
        p3.metric("Anskaffningsvärde", f"{total_cost:,.0f} kr".replace(",", " ") if total_cost > 0 else "—")
        p4.metric(
            "Orealiserad utveckling",
            f"{total_gain:+,.0f} kr".replace(",", " ") if not pd.isna(total_gain) else "—",
            delta=f"{total_gain_pct:+.1f}%" if not pd.isna(total_gain_pct) else None,
        )

        st.markdown("#### Justera Yahoo-tickers vid behov & hämta live-nyckeltal")
        st.caption("Om något bolag har fel börssuffix (t.ex. `.ST` för Stockholm, `.OL` för Oslo, inget suffix för USA) kan du redigera kolumnen **Yahoo Ticker** direkt nedan.")

        edited_port = st.data_editor(
            port_df,
            use_container_width=True,
            hide_index=True,
            disabled=["Namn", "Kortnamn", "Volym", "Marknadsvärde (SEK)", "GAV (SEK)", "GAV (lokal)", "Anskaffningsvärde (SEK)", "Utveckling (SEK)", "Utveckling (%)", "Portföljandel (%)"],
            column_config={
                "Marknadsvärde (SEK)": st.column_config.NumberColumn(format="%.2f kr"),
                "GAV (SEK)": st.column_config.NumberColumn(format="%.2f kr"),
                "Anskaffningsvärde (SEK)": st.column_config.NumberColumn(format="%.0f kr"),
                "Utveckling (SEK)": st.column_config.NumberColumn(format="%+.0f kr"),
                "Utveckling (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                "Portföljandel (%)": st.column_config.NumberColumn(format="%.2f%%"),
            }
        )
        st.session_state["portfolio_df"] = edited_port

        col_btn1, col_btn2 = st.columns([1, 2])
        with col_btn1:
            if st.button("🔄 Hämta Yahoo-nyckeltal för hela portföljen", type="primary"):
                tickers = [t for t in edited_port["Yahoo Ticker"].dropna().unique().tolist() if str(t).strip()]
                load_tickers_into_screener(tickers)
                st.success("Klart! Nyckeltalen är hämtade och syns nu nedan samt i Screener-fliken.")

        # Slå ihop portföljen med hämtad Yahoo-data om den finns
        if not st.session_state["screener_df"].empty:
            merged = edited_port.merge(
                st.session_state["screener_df"],
                left_on="Yahoo Ticker",
                right_on="Ticker",
                how="left",
            )
            matched = merged.dropna(subset=["DA (%)"])
            if not matched.empty:
                st.divider()
                st.markdown("#### Portföljens utdelningsanalys (berikad med Yahoo Finance)")
                # Viktad DA & uppskattad årlig utdelning i SEK
                matched = matched.copy()
                matched["Est. Årsutdelning (SEK)"] = matched["Marknadsvärde (SEK)"] * (matched["DA (%)"] / 100.0)
                est_annual_div = matched["Est. Årsutdelning (SEK)"].sum()
                weighted_da = (est_annual_div / matched["Marknadsvärde (SEK)"].sum() * 100.0) if matched["Marknadsvärde (SEK)"].sum() > 0 else 0.0

                m1, m2, m3 = st.columns(3)
                m1.metric("Viktad DA (matchade innehav)", f"{weighted_da:.2f}%")
                m2.metric("Est. årsutdelning (brutto)", f"{est_annual_div:,.0f} kr".replace(",", " "))
                m3.metric("Est. månadsutdelning i snitt", f"{est_annual_div / 12:,.0f} kr".replace(",", " "))

                g1, g2 = st.columns(2)
                with g1:
                    sec_alloc = matched.groupby("Sektor", as_index=False)["Marknadsvärde (SEK)"].sum()
                    fig_sec = px.pie(sec_alloc, names="Sektor", values="Marknadsvärde (SEK)", title="Sektorfördelning (SEK)", hole=0.45)
                    st.plotly_chart(fig_sec, use_container_width=True)
                with g2:
                    freq_alloc = matched.groupby("Frekvens", as_index=False)["Est. Årsutdelning (SEK)"].sum()
                    fig_freq = px.bar(freq_alloc, x="Frekvens", y="Est. Årsutdelning (SEK)", title="Estimerad utdelning per frekvens (SEK)")
                    st.plotly_chart(fig_freq, use_container_width=True)

                show_merged_cols = [
                    "Namn", "Yahoo Ticker", "Marknadsvärde (SEK)", "Portföljandel (%)",
                    "Sektor", "DA (%)", "FWD (%)", "Sektormedian DA (%)", "Payout Ratio (%)",
                    "3Y Growth (%)", "5Y Growth (%)", "Utdelningsår", "Frekvens", "P/E",
                    "Est. Årsutdelning (SEK)", "1 år (%)", "5 år (%)"
                ]
                st.dataframe(merged[show_merged_cols], use_container_width=True, hide_index=True)


# =========================================================
# FLIK 3: BOLAGSDETALJER & GRAFER
# =========================================================
with tab_details:
    df_s = st.session_state["screener_df"]
    if df_s.empty:
        st.info("Ladda in minst ett bolag i Screener-fliken eller din portfölj först för att se grafer och detaljer.")
    else:
        options = [f"{r['Ticker']} — {r['Bolag']}" for _, r in df_s.iterrows()]
        selected_label = st.selectbox("Välj bolag att läsa mer om", options)
        sel_ticker = selected_label.split(" — ")[0].strip()
        row = df_s[df_s["Ticker"] == sel_ticker].iloc[0]

        st.header(f"{row['Bolag']} ({row['Ticker']})")
        st.caption(f"{row['Sektor']} • {row['Bransch']} • {row['Land']} • Valuta: {row['Valuta']}")

        d1, d2, d3, d4, d5, d6 = st.columns(6)
        d1.metric("Kurs", f"{row['Kurs']:.2f} {row['Valuta']}" if not pd.isna(row["Kurs"]) else "—")
        d2.metric("DA / FWD", f"{row['DA (%)']}% / {row['FWD (%)']}%")
        d3.metric("Sektormedian DA", f"{row['Sektormedian DA (%)']}%", delta=f"{row['Vs Sektormedian (%-enh)']:+.2f} %-enh" if not pd.isna(row["Vs Sektormedian (%-enh)"]) else None)
        d4.metric("Payout Ratio", f"{row['Payout Ratio (%)']}%" if not pd.isna(row["Payout Ratio (%)"]) else "—")
        d5.metric("3Y / 5Y Growth", f"{row['3Y Growth (%)']}% / {row['5Y Growth (%)']}%")
        d6.metric("Utdelningsår / P/E", f"{row['Utdelningsår']} år • P/E {row['P/E']}")

        with st.spinner("Hämtar 10-årshistorik för grafer..."):
            hist, divs = fetch_charts_data(sel_ticker)

        ch1, ch2 = st.columns(2)
        with ch1:
            if not hist.empty:
                fig_price = go.Figure()
                fig_price.add_trace(go.Scatter(x=hist.index, y=hist["Close"], mode="lines", name="Justerad stängningskurs"))
                fig_price.update_layout(
                    title="Kursutveckling (upp till 10 år, justerad)",
                    xaxis_title="Datum",
                    yaxis_title=f"Kurs ({row['Valuta']})",
                    xaxis=dict(
                        rangeselector=dict(
                            buttons=[
                                dict(count=1, label="1M", step="month", stepmode="backward"),
                                dict(count=3, label="3M", step="month", stepmode="backward"),
                                dict(count=6, label="6M", step="month", stepmode="backward"),
                                dict(count=1, label="1Å", step="year", stepmode="backward"),
                                dict(count=3, label="3Å", step="year", stepmode="backward"),
                                dict(count=5, label="5Å", step="year", stepmode="backward"),
                                dict(step="all", label="10Å"),
                            ]
                        )
                    ),
                    height=420,
                )
                st.plotly_chart(fig_price, use_container_width=True)
            else:
                st.warning("Ingen kurshistorik tillgänglig.")

        with ch2:
            if divs is not None and not divs.empty:
                ann_div = divs[divs > 0].groupby(divs[divs > 0].index.year).sum().tail(12)
                fig_div = px.bar(
                    x=ann_div.index.astype(str),
                    y=ann_div.values,
                    labels={"x": "År", "y": f"Utdelning per aktie ({row['Valuta']})"},
                    title="Årlig utdelningshistorik (senaste 12 åren)",
                )
                fig_div.update_layout(height=420)
                st.plotly_chart(fig_div, use_container_width=True)
            else:
                st.info("Inga utdelningar registrerade hos Yahoo Finance.")

        st.subheader("Kursutveckling per period")
        perf_cols = ["1 mån (%)", "3 mån (%)", "6 mån (%)", "1 år (%)", "3 år (%)", "5 år (%)", "10 år (%)"]
        st.dataframe(pd.DataFrame([row[perf_cols]]), use_container_width=True, hide_index=True)

        st.subheader("Om bolaget")
        st.write(row["_summary"])
        if row["_website"]:
            st.markdown(f"Hemsida: {row['_website']}")
