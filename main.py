import os
import time
import math
from datetime import datetime, timedelta
from typing import List, Optional, Literal, Dict, Any
import asyncio

import httpx
import numpy as np
from scipy.stats import poisson
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

APIFOOTBALL_KEY = os.getenv("APIFOOTBALL_KEY", "")
ODDS_API_KEY = os.getenv("ODDS_API_KEY", "")
DEFAULT_TIMEZONE = os.getenv("DEFAULT_TIMEZONE", "Africa/Abidjan")

APIFOOTBALL_BASE = "https://v3.football.api-sports.io"
ODDS_API_BASE = "https://api.the-odds-api.com/v4"

app = FastAPI(
    title="ApexQuant Football Engine API",
    version="2.0.0",
    description="Analyse statistique Live & Pré-Match (Loi de Poisson, +EV, Kelly, Optimiseur Cote Cible)"
)

# Autorise le frontend Web / Mobile à interroger ce serveur sans blocage CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cache mémoire intelligent pour économiser les quotas API
_CACHE: Dict[str, Dict[str, Any]] = {}


def get_cache(key: str, ttl_seconds: int) -> Optional[Any]:
    entry = _CACHE.get(key)
    if entry and (time.time() - entry["ts"] < ttl_seconds):
        return entry["data"]
    return None


def set_cache(key: str, data: Any) -> None:
    _CACHE[key] = {"ts": time.time(), "data": data}
    
async def fetch_team_form(client: httpx.AsyncClient, team_name: str) -> Optional[Dict[str, Any]]:
    if not APIFOOTBALL_KEY or not team_name:
        return None
    norm = _norm_team(team_name)
    if not norm:
        return None
    cache_key = f"af_form_v1_{norm}"
    cached = get_cache(cache_key, ttl_seconds=86400)
    if cached is not None:
        return cached if cached else None

    headers = {"x-apisports-key": APIFOOTBALL_KEY}
    try:
        id_cache_key = f"af_team_id_{norm}"
        team_id = get_cache(id_cache_key, ttl_seconds=604800)
        if team_id is None:
            t_resp = await client.get(
                f"{APIFOOTBALL_BASE}/teams",
                headers=headers,
                params={"search": team_name}
            )
            if t_resp.status_code != 200:
                set_cache(cache_key, {})
                return None
            t_list = t_resp.json().get("response", [])
            if not t_list:
                set_cache(cache_key, {})
                return None
            team_id = t_list[0].get("team", {}).get("id")
            if not team_id:
                set_cache(cache_key, {})
                return None
            set_cache(id_cache_key, team_id)

        f_resp = await client.get(
            f"{APIFOOTBALL_BASE}/fixtures",
            headers=headers,
            params={"team": team_id, "last": 5, "status": "FT-AET-PEN"}
        )
        if f_resp.status_code != 200:
            set_cache(cache_key, {})
            return None
        matches = f_resp.json().get("response", [])
        if not matches:
            set_cache(cache_key, {})
            return None

        pts = 0
        gf = 0
        ga = 0
        form_chars = []
        for m in matches:
            teams = m.get("teams", {})
            goals = m.get("goals", {})
            is_home = (teams.get("home", {}).get("id") == team_id)
            gh = int(goals.get("home") or 0)
            ga_m = int(goals.get("away") or 0)
            scored = gh if is_home else ga_m
            conceded = ga_m if is_home else gh
            gf += scored
            ga += conceded
            if scored > conceded:
                pts += 3
                form_chars.append("V")
            elif scored == conceded:
                pts += 1
                form_chars.append("N")
            else:
                form_chars.append("D")

        n = len(matches)
        result = {
            "ppg": round(pts / n, 2),
            "gf_avg": round(gf / n, 2),
            "ga_avg": round(ga / n, 2),
            "form": " ".join(form_chars),
            "played": n,
        }
        set_cache(cache_key, result)
        return result
    except Exception:
        set_cache(cache_key, {})
        return None


def _adjust_prob_with_form(base_prob: float, code: str, home_form: Optional[Dict], away_form: Optional[Dict]) -> float:
    if not home_form or not away_form:
        return base_prob
    diff = home_form["ppg"] - away_form["ppg"]
    total_goals = (home_form["gf_avg"] + home_form["ga_avg"] + away_form["gf_avg"] + away_form["ga_avg"]) / 2.0
    adj = 0.0
    if code == "1": adj = diff * 2.8
    elif code == "2": adj = -diff * 2.8
    elif code == "1X": adj = max(-6.0, min(6.0, diff * 1.8))
    elif code == "X2": adj = max(-6.0, min(6.0, -diff * 1.8))
    elif code == "O1.5": adj = (total_goals - 2.3) * 3.0
    elif code == "O2.5": adj = (total_goals - 2.6) * 3.5
    elif code == "U2.5": adj = (2.6 - total_goals) * 3.5
    elif code == "U3.5": adj = (3.2 - total_goals) * 2.5
    return round(min(97.0, max(5.0, base_prob + adj)), 1)

# ==============================================================================
# 1. MODÈLES DE DONNÉES (PYDANTIC)
# ==============================================================================

class MarketOption(BaseModel):
    market_code: str          # ex: "1", "1X", "X2", "O1.5", "O2.5", "BTTS_Y", "NEXT_GOAL_15"
    label: str                # ex: "Victoire Domicile", "Plus de 1.5 buts"
    bookmaker_odds: float
    model_prob: float         # Probabilité calculée (0.0 à 1.0)
    fair_odds: float
    ev_percent: float         # Espérance de gain (+EV %)
    confidence_score: int     # Indice de confiance sur 100


class AnalyzedMatch(BaseModel):
    fixture_id: int
    league_name: str
    league_country: str
    kickoff_utc: str
    local_day_label: str
    local_time_label: str
    status_short: str         # NS, 1H, HT, 2H, FT...
    is_live: bool
    elapsed_minute: Optional[int] = None
    home_team: str
    away_team: str
    home_goals: int = 0
    away_goals: int = 0
    lambda_home_rem: float
    lambda_away_rem: float
    markets: List[MarketOption]


class TicketRequest(BaseModel):
    target_odds: float = Field(default=4.0, ge=1.3, le=50.0)
    mode: Literal["live", "today", "week", "mixed"] = "mixed"
    risk_profile: Literal["safe", "balanced", "aggressive"] = "safe"
    bankroll: float = Field(default=50000.0, gt=0)
    currency: str = "FCFA"
    max_legs: int = Field(default=4, ge=2, le=6)


class TicketLeg(BaseModel):
    fixture_id: int
    league_name: str
    match_title: str
    kickoff_info: str
    is_live: bool
    selection_label: str
    odds: float
    model_prob_percent: float
    ev_percent: float
    confidence_score: int
    
    
class CheckLegItem(BaseModel):
    ticketId: str
    legIdx: int
    title: str
    code: Optional[str] = ""
    sport: Optional[str] = "Football"
    date: Optional[str] = None


class CheckResultsRequest(BaseModel):
    legs: List[CheckLegItem]


class OptimizedTicketResponse(BaseModel):
    status: str
    mode: str
    risk_profile: str
    target_odds: float
    total_odds: float
    combined_prob_percent: float
    expected_value_percent: float
    recommended_stake: float
    potential_payout: float
    currency: str
    legs: List[TicketLeg]


# ==============================================================================
# 2. MOTEUR MATHÉMATIQUE : LOI DE POISSON (PRÉ-MATCH & TEMPS RÉEL LIVE)
# ==============================================================================

def compute_poisson_markets(
    lambda_home: float,
    lambda_away: float,
    home_goals: int,
    away_goals: int,
    is_live: bool,
    elapsed_minute: Optional[int],
    raw_odds: Dict[str, float]
) -> tuple[float, float, List[MarketOption]]:
    """
    Calcule la matrice de scores exacts 7x7 sur les buts restants.
    En LIVE, ajuste lambda proportionnellement au temps restant.
    """
    if is_live and elapsed_minute is not None:
        remaining_mins = max(1.0, 90.0 - float(elapsed_minute))
        time_factor = remaining_mins / 90.0
    else:
        remaining_mins = 90.0
        time_factor = 1.0

    lam_h_rem = max(0.05, lambda_home * time_factor)
    lam_a_rem = max(0.05, lambda_away * time_factor)

    max_g = 7
    prob_h = [poisson.pmf(i, lam_h_rem) for i in range(max_g)]
    prob_a = [poisson.pmf(j, lam_a_rem) for j in range(max_g)]
    matrix = np.outer(prob_h, prob_a)

    p_home_win = 0.0
    p_draw = 0.0
    p_away_win = 0.0
    p_over_15 = 0.0
    p_over_25 = 0.0
    p_under_35 = 0.0
    p_btts = 0.0

    for i in range(max_g):
        for j in range(max_g):
            p = float(matrix[i, j])
            final_h = home_goals + i
            final_a = away_goals + j
            total_g = final_h + final_a

            if final_h > final_a:
                p_home_win += p
            elif final_h == final_a:
                p_draw += p
            else:
                p_away_win += p

            if total_g > 1.5:
                p_over_15 += p
            if total_g > 2.5:
                p_over_25 += p
            if total_g < 3.5:
                p_under_35 += p
            if final_h >= 1 and final_a >= 1:
                p_btts += p

    # Probabilité d'au moins 1 but dans les 15 prochaines minutes (spécial LIVE)
    window_15 = min(15.0, remaining_mins) / max(1.0, remaining_mins)
    lam_15 = (lam_h_rem + lam_a_rem) * window_15
    p_goal_next_15 = 1.0 - math.exp(-lam_15)

    candidates = [
        ("1", "Victoire Domicile (1)", p_home_win, raw_odds.get("1", 0.0)),
        ("2", "Victoire Extérieur (2)", p_away_win, raw_odds.get("2", 0.0)),
        ("1X", "Double Chance 1X", p_home_win + p_draw, raw_odds.get("1X", 0.0)),
        ("X2", "Double Chance X2", p_away_win + p_draw, raw_odds.get("X2", 0.0)),
        ("O1.5", "Plus de 1.5 buts", p_over_15, raw_odds.get("O1.5", 0.0)),
        ("O2.5", "Plus de 2.5 buts", p_over_25, raw_odds.get("O2.5", 0.0)),
        ("U3.5", "Moins de 3.5 buts", p_under_35, raw_odds.get("U3.5", 0.0)),
        ("BTTS_Y", "Les 2 équipes marquent : Oui", p_btts, raw_odds.get("BTTS_Y", 0.0)),
    ]

    if is_live and elapsed_minute is not None and elapsed_minute < 82:
        # Cote estimée si le bookmaker ne fournit pas directement le marché 15 min
        est_15_odds = raw_odds.get("NEXT_15", round(min(3.5, max(1.30, (1.0 / max(0.25, p_goal_next_15)) * 0.94)), 2))
        candidates.append(("NEXT_15", "But dans les 15 prochaines min (Live)", p_goal_next_15, est_15_odds))

    markets: List[MarketOption] = []
    for code, label, prob, bk_odds in candidates:
        prob = min(0.96, max(0.03, prob))
        fair_odds = round(1.0 / prob, 2)
        # Si aucune cote bookmaker reçue pour un marché secondaire, on dérive une cote réaliste avec marge bookmaker 6%
        if bk_odds <= 1.01:
            bk_odds = round(max(1.12, fair_odds * 0.94), 2)

        ev = ((prob * bk_odds) - 1.0) * 100.0
        # Score de confiance combinant probabilité brute et avantage mathématique (+EV)
        confidence = int(min(96, max(35, round((prob * 85) + max(0, ev * 1.2)))))

        markets.append(
            MarketOption(
                market_code=code,
                label=label,
                bookmaker_odds=round(bk_odds, 2),
                model_prob=round(prob, 4),
                fair_odds=fair_odds,
                ev_percent=round(ev, 2),
                confidence_score=confidence,
            )
        )

    return round(lam_h_rem, 2), round(lam_a_rem, 2), markets


# ==============================================================================
# 3. CONNECTEURS API TEMPS RÉEL (API-FOOTBALL V3 & THE ODDS API V4)
# ==============================================================================

async def fetch_fixture_stats(client: httpx.AsyncClient, fixture_id: int) -> Optional[Dict[str, Any]]:
    """Récupère TOUTES les stats du match en 1 seul appel API-Football."""
    if not APIFOOTBALL_KEY or not fixture_id:
        return None
    cache_key = f"af_stats_{fixture_id}"
    cached = get_cache(cache_key, ttl_seconds=86400)
    if cached is not None:
        return cached
    headers = {"x-apisports-key": APIFOOTBALL_KEY}
    try:
        resp = await client.get(
            f"{APIFOOTBALL_BASE}/fixtures/statistics",
            headers=headers,
            params={"fixture": fixture_id}
        )
        if resp.status_code != 200:
            return None
        teams_stats = resp.json().get("response", [])
        if len(teams_stats) < 2:
            return None

        def _get(ts, stat_type):
            for st in ts.get("statistics", []):
                if st.get("type") == stat_type and st.get("value") is not None:
                    v = str(st.get("value")).replace("%", "").strip()
                    try:
                        return int(float(v))
                    except Exception:
                        return 0
            return 0

        def _pair(stat_type):
            h = _get(teams_stats[0], stat_type)
            a = _get(teams_stats[1], stat_type)
            return {"home": h, "away": a, "total": h + a}

        yellow = _pair("Yellow Cards")
        red = _pair("Red Cards")
        data = {
            "corners": _pair("Corner Kicks"),
            "yellow": yellow,
            "red": red,
            "cards_total": yellow["total"] + red["total"],
            "shots_on_goal": _pair("Shots on Goal"),
            "total_shots": _pair("Total Shots"),
            "blocked_shots": _pair("Blocked Shots"),
            "possession": _pair("Ball Possession"),
            "offsides": _pair("Offsides"),
            "fouls": _pair("Fouls"),
            "saves": _pair("Goalkeeper Saves"),
            "passes_total": _pair("Total passes"),
            "passes_pct": _pair("Passes %"),
        }
        set_cache(cache_key, data)
        return data
    except Exception:
        return None


async def fetch_api_football_fixtures(mode: str, timezone: str) -> List[Dict[str, Any]]:
    """
    Récupère les matchs réels depuis API-Football v3.
    - mode == 'live' -> /fixtures?live=all
    - mode == 'today' -> /fixtures?date=YYYY-MM-DD
    - mode == 'week' -> dates J à J+4
    """
    if not APIFOOTBALL_KEY:
        raise HTTPException(
            status_code=500,
            detail="Clé APIFOOTBALL_KEY manquante dans le fichier .env"
        )

    headers = {"x-apisports-key": APIFOOTBALL_KEY}
    fixtures: List[Dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=15.0) as client:
        if mode == "live":
            cache_key = "af_live"
            cached = get_cache(cache_key, ttl_seconds=25)
            if cached is not None:
                return cached

            resp = await client.get(
                f"{APIFOOTBALL_BASE}/fixtures",
                headers=headers,
                params={"live": "all", "timezone": timezone}
            )
            resp.raise_for_status()
            fixtures = resp.json().get("response", [])
            set_cache(cache_key, fixtures)
        else:
            days = 1 if mode == "today" else 4
            for offset in range(days):
                target_date = (datetime.utcnow() + timedelta(days=offset)).strftime("%Y-%m-%d")
                cache_key = f"af_date_{target_date}_{timezone}"
                cached = get_cache(cache_key, ttl_seconds=900)
                if cached is not None:
                    fixtures.extend(cached)
                    continue

                resp = await client.get(
                    f"{APIFOOTBALL_BASE}/fixtures",
                    headers=headers,
                    params={"date": target_date, "timezone": timezone}
                )
                resp.raise_for_status()
                day_data = resp.json().get("response", [])
                set_cache(cache_key, day_data)
                fixtures.extend(day_data)

    return fixtures


async def fetch_odds_map() -> Dict[str, Dict[str, float]]:
    """
    Interroge The Odds API v4 (sport='upcoming' pour couvrir tous les championnats
    en direct et à venir en une seule requête économique).
    """
    if not ODDS_API_KEY:
        return {}

    cache_key = "the_odds_upcoming"
    cached = get_cache(cache_key, ttl_seconds=43200)
    if cached is not None:
        return cached

    odds_lookup: Dict[str, Dict[str, float]] = {}
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(
            f"{ODDS_API_BASE}/sports/upcoming/odds/",
            params={
                "apiKey": ODDS_API_KEY,
                "regions": "eu",
                "markets": "h2h,totals",
                "oddsFormat": "decimal",
            }
        )
        if resp.status_code != 200:
            return {}

        for event in resp.json():
            home = event.get("home_team", "").lower().strip()
            away = event.get("away_team", "").lower().strip()
            key = f"{home}_vs_{away}"
            parsed: Dict[str, float] = {}

            bookmakers = event.get("bookmakers", [])
            if bookmakers:
                for mkt in bookmakers[0].get("markets", []):
                    if mkt["key"] == "h2h":
                        for out in mkt.get("outcomes", []):
                            if out["name"].lower().strip() == home:
                                parsed["1"] = float(out["price"])
                            elif out["name"].lower().strip() == away:
                                parsed["2"] = float(out["price"])
                            else:
                                parsed["X"] = float(out["price"])
                    elif mkt["key"] == "totals":
                        for out in mkt.get("outcomes", []):
                            if out.get("point") == 2.5 and out["name"] == "Over":
                                parsed["O2.5"] = float(out["price"])
                            elif out.get("point") == 1.5 and out["name"] == "Over":
                                parsed["O1.5"] = float(out["price"])

                if "1" in parsed and "X" in parsed:
                    parsed["1X"] = round(1.0 / ((1.0 / parsed["1"]) + (1.0 / parsed["X"])), 2)
                if "2" in parsed and "X" in parsed:
                    parsed["X2"] = round(1.0 / ((1.0 / parsed["2"]) + (1.0 / parsed["X"])), 2)

            odds_lookup[key] = parsed

    set_cache(cache_key, odds_lookup)
    return odds_lookup


def estimate_lambdas_from_odds_and_context(raw_odds: Dict[str, float]) -> tuple[float, float]:
    """
    Déduit les forces offensives attendues (lambda_home, lambda_away) à partir des cotes
    implicites du marché lorsqu'elles sont disponibles, ou d'une base calibrée.
    """
    o1 = raw_odds.get("1", 0.0)
    o2 = raw_odds.get("2", 0.0)
    if o1 > 1.05 and o2 > 1.05:
        p1 = 1.0 / o1
        p2 = 1.0 / o2
        total_p = p1 + p2
        ratio = p1 / max(0.01, total_p)
        base_goals = 2.65
        lam_h = round(max(0.45, min(3.4, base_goals * ratio * 1.08)), 2)
        lam_a = round(max(0.35, min(3.1, base_goals * (1.0 - ratio) * 0.96)), 2)
        return lam_h, lam_a
    return 1.48, 1.18


def format_kickoff_labels(iso_date: str) -> tuple[str, str]:
    dt = datetime.fromisoformat(iso_date.replace("Z", "+00:00"))
    now = datetime.now(dt.tzinfo)
    diff_days = (dt.date() - now.date()).days
    if diff_days == 0:
        day_lbl = "Aujourd'hui"
    elif diff_days == 1:
        day_lbl = "Demain"
    else:
        jours = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]
        day_lbl = f"{jours[dt.weekday()]} {dt.strftime('%d/%m')}"
    return day_lbl, dt.strftime("%H:%M")


async def build_analyzed_matches(mode: str, timezone: str) -> List[AnalyzedMatch]:
    raw_fixtures = await fetch_api_football_fixtures(mode, timezone)
    odds_map = await fetch_odds_map()

    live_statuses = {"1H", "HT", "2H", "ET", "P", "BT", "LIVE"}
    finished_statuses = {"FT", "AET", "PEN", "CANC", "ABD", "PST"}

    results: List[AnalyzedMatch] = []
    for item in raw_fixtures:
        fx = item.get("fixture", {})
        lg = item.get("league", {})
        teams = item.get("teams", {})
        goals = item.get("goals", {})

        status_short = fx.get("status", {}).get("short", "NS")
        if status_short in finished_statuses:
            continue

        is_live = status_short in live_statuses
        if mode == "live" and not is_live:
            continue

        home_name = teams.get("home", {}).get("name", "Home")
        away_name = teams.get("away", {}).get("name", "Away")
        lookup_key = f"{home_name.lower().strip()}_vs_{away_name.lower().strip()}"
        raw_odds = odds_map.get(lookup_key, {})

        lam_h, lam_a = estimate_lambdas_from_odds_and_context(raw_odds)
        h_goals = int(goals.get("home") or 0)
        a_goals = int(goals.get("away") or 0)
        elapsed = fx.get("status", {}).get("elapsed")

        lam_h_rem, lam_a_rem, markets = compute_poisson_markets(
            lambda_home=lam_h,
            lambda_away=lam_a,
            home_goals=h_goals,
            away_goals=a_goals,
            is_live=is_live,
            elapsed_minute=elapsed,
            raw_odds=raw_odds,
        )

        day_lbl, time_lbl = format_kickoff_labels(fx.get("date"))

        results.append(
            AnalyzedMatch(
                fixture_id=fx.get("id"),
                league_name=lg.get("name", "Compétition"),
                league_country=lg.get("country", "Monde"),
                kickoff_utc=fx.get("date"),
                local_day_label=day_lbl,
                local_time_label=time_lbl,
                status_short=status_short,
                is_live=is_live,
                elapsed_minute=elapsed,
                home_team=home_name,
                away_team=away_name,
                home_goals=h_goals,
                away_goals=a_goals,
                lambda_home_rem=lam_h_rem,
                lambda_away_rem=lam_a_rem,
                markets=markets,
            )
        )

    return results


# ==============================================================================
# 4. ENDPOINTS API (SCANNER + GÉNÉRATEUR DE COTE CIBLE)
# ==============================================================================
def _evaluate_pick_with_stat(
    code: str,
    home_goals: int,
    away_goals: int,
    ht_home: Optional[int] = None,
    ht_away: Optional[int] = None,
    stats: Optional[Dict[str, Any]] = None,
) -> tuple[Optional[str], str]:
    total = home_goals + away_goals
    c = (code or "").upper().strip()

    if c == "1":
        return ("WON" if home_goals > away_goals else "LOST"), f"Score {home_goals}-{away_goals}"
    if c == "2":
        return ("WON" if away_goals > home_goals else "LOST"), f"Score {home_goals}-{away_goals}"
    if c == "X":
        return ("WON" if home_goals == away_goals else "LOST"), f"Score {home_goals}-{away_goals}"
    if c == "1X":
        return ("WON" if home_goals >= away_goals else "LOST"), f"Score {home_goals}-{away_goals}"
    if c == "X2":
        return ("WON" if away_goals >= home_goals else "LOST"), f"Score {home_goals}-{away_goals}"
    if c == "12":
        return ("WON" if home_goals != away_goals else "LOST"), f"Score {home_goals}-{away_goals}"

    if c.startswith("O"):
        try:
            line = float(c[1:])
            return ("WON" if total > line else "LOST"), f"{total} but(s) ({home_goals}-{away_goals})"
        except Exception:
            return None, ""
    if c.startswith("U"):
        try:
            line = float(c[1:])
            return ("WON" if total < line else "LOST"), f"{total} but(s) ({home_goals}-{away_goals})"
        except Exception:
            return None, ""

    if c in ("BTTS", "BTTS_Y"):
        ok = (home_goals >= 1 and away_goals >= 1)
        return ("WON" if ok else "LOST"), f"2 équipes marquent : {'Oui' if ok else 'Non'} ({home_goals}-{away_goals})"

    if c.startswith("1H_O") and ht_home is not None and ht_away is not None:
        try:
            line = float(c[4:])
            ht_tot = ht_home + ht_away
            return ("WON" if ht_tot > line else "LOST"), f"1re MT : {ht_tot} but(s) ({ht_home}-{ht_away})"
        except Exception:
            return None, ""

    if c.startswith("2H_O") and ht_home is not None and ht_away is not None:
        try:
            line = float(c[4:])
            sh_h = max(0, home_goals - ht_home)
            sh_a = max(0, away_goals - ht_away)
            sh_tot = sh_h + sh_a
            return ("WON" if sh_tot > line else "LOST"), f"2e MT : {sh_tot} but(s) ({sh_h}-{sh_a})"
        except Exception:
            return None, ""

    if stats is not None:
        stat_rules = [
            ("COR_O", stats["corners"], "corners"),
            ("CARD_O", {"total": stats["cards_total"], "home": stats["yellow"]["home"] + stats["red"]["home"], "away": stats["yellow"]["away"] + stats["red"]["away"]}, "cartons"),
            ("YEL_O", stats["yellow"], "cartons jaunes"),
            ("RED_O", stats["red"], "cartons rouges"),
            ("SOT_O", stats["shots_on_goal"], "tirs cadrés"),
            ("SHOT_O", stats["total_shots"], "tirs"),
            ("OFF_O", stats["offsides"], "hors-jeu"),
            ("FOUL_O", stats["fouls"], "fautes"),
            ("SAVE_O", stats["saves"], "arrêts"),
        ]
        for prefix, sdata, lbl in stat_rules:
            if c.startswith(prefix):
                try:
                    line = float(c[len(prefix):])
                    return ("WON" if sdata["total"] > line else "LOST"), f"{sdata['total']} {lbl} ({sdata['home']}-{sdata['away']})"
                except Exception:
                    return None, ""

    
    return None, ""
@app.get("/health")
async def health_check():
    return {
        "status": "online",
        "apifootball_configured": bool(APIFOOTBALL_KEY),
        "odds_api_configured": bool(ODDS_API_KEY),
        "timezone": DEFAULT_TIMEZONE,
    }
@app.post("/api/check-results")
async def check_results(req: CheckResultsRequest):
    if not APIFOOTBALL_KEY:
        return {"results": [], "message": "Clé APIFOOTBALL_KEY manquante."}
    headers = {"x-apisports-key": APIFOOTBALL_KEY}
    now = datetime.utcnow()
    dates = {(now + timedelta(days=o)).strftime("%Y-%m-%d") for o in (-1, 0, 1)}
    for leg in req.legs:
        if leg.date: dates.add(leg.date[:10])
    finished_matches = []
    async with httpx.AsyncClient(timeout=15.0) as client:
        for d_str in sorted(dates):
            cache_key = f"af_ft_{d_str}"
            day_data = get_cache(cache_key, ttl_seconds=600)
            if day_data is None:
                try:
                    resp = await client.get(f"{APIFOOTBALL_BASE}/fixtures", headers=headers, params={"date": d_str, "timezone": DEFAULT_TIMEZONE})
                    if resp.status_code != 200: continue
                    day_data = resp.json().get("response", [])
                    set_cache(cache_key, day_data)
                except Exception: continue
            for item in day_data:
                if item.get("fixture", {}).get("status", {}).get("short", "") not in {"FT", "AET", "PEN"}: continue
                g = item.get("goals", {})
                if g.get("home") is None or g.get("away") is None: continue
                t = item.get("teams", {})
                ht = (item.get("score") or {}).get("halftime") or {}
                finished_matches.append({
                    "fixture_id": item.get("fixture", {}).get("id"),
                    "nh": _norm_team(t.get("home", {}).get("name") or ""),
                    "na": _norm_team(t.get("away", {}).get("name") or ""),
                    "gh": int(g["home"]),
                    "ga": int(g["away"]),
                    "ht_h": int(ht["home"]) if ht.get("home") is not None else None,
                    "ht_a": int(ht["away"]) if ht.get("away") is not None else None,
                })
    results = []
    for leg in req.legs:
        if (leg.sport or "Football") != "Football": continue
        parts = re.split(r"\s+vs\s+", leg.title or "", flags=re.IGNORECASE)
        if len(parts) != 2: continue
        nh, na = _norm_team(parts[0]), _norm_team(parts[1])
        fm = next((m for m in finished_matches if (nh == m["nh"] and na == m["na"]) or ((nh in m["nh"] or m["nh"] in nh) and (na in m["na"] or m["na"] in na))), None)
        if not fm: continue
        code_up = (leg.code or "").upper().strip()
        stats_data = None
        stat_prefixes = ("COR_", "CARD_", "YEL_", "RED_", "SOT_", "SHOT_", "OFF_", "FOUL_", "SAVE_")
        if code_up.startswith(stat_prefixes) and fm.get("fixture_id"):
            stats_data = await fetch_fixture_stats(client, fm["fixture_id"])

        v, actual_stat = _evaluate_pick_with_stat(
                code_up,
                fm["gh"],
                fm["ga"],
                ht_home=fm.get("ht_h"),
                ht_away=fm.get("ht_a"),
                stats=stats_data,
            )
        if v:
            results.append({
                    "ticketId": leg.ticketId,
                    "legIdx": leg.legIdx,
                    "result": v,
                    "score": f"{fm['gh']}-{fm['ga']}",
                    "actualStat": actual_stat,
            })
    return {"results": results, "checked": len(req.legs), "updated": len(results)}
@app.get("/health")
async def health_check():
    return {
        "status": "online",
        "apifootball_configured": bool(APIFOOTBALL_KEY),
        "odds_api_configured": bool(ODDS_API_KEY),
        "timezone": DEFAULT_TIMEZONE,
    }
@app.get("/api/matches", response_model=List[AnalyzedMatch])
async def get_matches(
    mode: Literal["live", "today", "week"] = Query(default="today"),
    timezone: str = Query(default=DEFAULT_TIMEZONE)
):
    """Retourne tous les matchs analysés (en direct, aujourd'hui ou semaine)."""
    return await build_analyzed_matches(mode=mode, timezone=timezone)


@app.post("/api/optimize-ticket", response_model=OptimizedTicketResponse)
async def optimize_ticket(req: TicketRequest):
    """
    Assemble automatiquement le ticket le plus sûr possible autour de `target_odds`
    (ex: 4.00) à partir des matchs LIVE, du jour ou de la semaine.
    """
    fetch_mode = "week" if req.mode == "mixed" else req.mode
    matches = await build_analyzed_matches(mode=fetch_mode, timezone=DEFAULT_TIMEZONE)

    if req.mode == "live":
        matches = [m for m in matches if m.is_live]

    # Seuils de sélection selon le profil de risque
    min_prob_map = {"safe": 0.66, "balanced": 0.56, "aggressive": 0.45}
    min_prob = min_prob_map[req.risk_profile]

    # Extraction de la meilleure option par match (1 sélection max par match)
    pool: List[tuple[AnalyzedMatch, MarketOption]] = []
    for m in matches:
        valid_mkts = [
            mk for mk in m.markets
            if mk.model_prob >= min_prob and 1.18 <= mk.bookmaker_odds <= 2.40
        ]
        if not valid_mkts:
            continue
        # Tri par indice de confiance puis EV
        best_mkt = sorted(valid_mkts, key=lambda x: (x.confidence_score, x.ev_percent), reverse=True)[0]
        pool.append((m, best_mkt))

    # Tri global des meilleurs matchs disponibles
    pool.sort(key=lambda pair: (pair[1].confidence_score, pair[1].model_prob), reverse=True)
    top_pool = pool[:18]

    if len(top_pool) < 2:
        raise HTTPException(
            status_code=404,
            detail="Pas assez de matchs répondant aux critères de sécurité actuels. Essayez le mode 'mixed' ou le profil 'balanced'."
        )

    # Recherche par faisceau (Beam Search) de la combinaison la plus proche de target_odds
    best_combo: List[tuple[AnalyzedMatch, MarketOption]] = []
    best_score = -1e9

    def search(idx: int, current: List[tuple[AnalyzedMatch, MarketOption]], prod_odds: float, prod_prob: float):
        nonlocal best_combo, best_score
        if 2 <= len(current) <= req.max_legs:
            distance_penalty = abs(prod_odds - req.target_odds) * 25.0
            prob_bonus = prod_prob * 100.0
            score = prob_bonus - distance_penalty
            if score > best_score:
                best_score = score
                best_combo = list(current)

        if len(current) >= req.max_legs or idx >= len(top_pool):
            return

        for i in range(idx, len(top_pool)):
            m, mk = top_pool[i]
            new_odds = prod_odds * mk.bookmaker_odds
            if new_odds <= req.target_odds * 1.35:
                current.append((m, mk))
                search(i + 1, current, new_odds, prod_prob * mk.model_prob)
                current.pop()

    search(0, [], 1.0, 1.0)

    if not best_combo:
        best_combo = top_pool[:2]

    total_odds = 1.0
    combined_prob = 1.0
    legs: List[TicketLeg] = []

    for m, mk in best_combo:
        total_odds *= mk.bookmaker_odds
        combined_prob *= mk.model_prob
        kickoff_txt = f"LIVE {m.elapsed_minute}'" if m.is_live else f"{m.local_day_label} • {m.local_time_label}"
        legs.append(
            TicketLeg(
                fixture_id=m.fixture_id,
                league_name=f"{m.league_name} ({m.league_country})",
                match_title=f"{m.home_team} vs {m.away_team}",
                kickoff_info=kickoff_txt,
                is_live=m.is_live,
                selection_label=mk.label,
                odds=mk.bookmaker_odds,
                model_prob_percent=round(mk.model_prob * 100, 1),
                ev_percent=mk.ev_percent,
                confidence_score=mk.confidence_score,
            )
        )

    total_odds = round(total_odds, 2)
    combined_ev = ((combined_prob * total_odds) - 1.0) * 100.0

    # Critère de Kelly fractionné (0.25x Kelly, plafonné à 5% de la bankroll)
    b = total_odds - 1.0
    q = 1.0 - combined_prob
    kelly_fraction = max(0.0, ((b * combined_prob) - q) / max(0.01, b)) * 0.25
    safe_fraction = min(0.05, max(0.01, kelly_fraction))
    recommended_stake = round(req.bankroll * safe_fraction, 0 if req.currency == "FCFA" else 2)

    return OptimizedTicketResponse(
        status="success",
        mode=req.mode,
        risk_profile=req.risk_profile,
        target_odds=req.target_odds,
        total_odds=total_odds,
        combined_prob_percent=round(combined_prob * 100, 1),
        expected_value_percent=round(combined_ev, 2),
        recommended_stake=recommended_stake,
        potential_payout=round(recommended_stake * total_odds, 0 if req.currency == "FCFA" else 2),
        currency=req.currency,
        legs=legs,
    )
    
SUPPORTED_SPORT_PREFIXES = (
    "soccer_",
    "tennis_",
    "basketball_",
    "volleyball_",
    "icehockey_",
    "handball_",
    "rugby",
    "americanfootball_",
    "baseball_",
    "mma_",
    "boxing_",
)


def _sport_label(sport_key: str) -> str:
    sk = (sport_key or "").lower()
    if sk.startswith("soccer_"):
        return "Football"
    if sk.startswith("tennis_"):
        return "Tennis"
    if sk.startswith("basketball_"):
        return "Basketball"
    if sk.startswith("volleyball_"):
        return "Volleyball"
    if sk.startswith("icehockey_"):
        return "Hockey"
    if sk.startswith("handball_"):
        return "Handball"
    if sk.startswith("rugby"):
        return "Rugby"
    if sk.startswith("americanfootball_"):
        return "Football US"
    if sk.startswith("baseball_"):
        return "Baseball"
    if sk.startswith(("mma_", "boxing_")):
        return "Combat"
    return "Autre"


async def fetch_active_sports(client: httpx.AsyncClient) -> List[str]:
    """Récupère la liste des ligues actives (cache 6h pour économiser le quota)."""
    cache_key = "the_odds_active_sports_v1"
    cached = get_cache(cache_key, ttl_seconds=21600)
    if cached is not None:
        return cached

    keys: List[str] = []
    try:
        resp = await client.get(
            f"{ODDS_API_BASE}/sports",
            params={"apiKey": ODDS_API_KEY},
        )
        if resp.status_code == 200:
            for sp in resp.json():
                k = sp.get("key", "")
                if sp.get("active") and k.startswith(SUPPORTED_SPORT_PREFIXES):
                    keys.append(k)
    except Exception:
        keys = []

    # Limite de sécurité pour préserver votre quota mensuel
    keys = keys[:8]
    if keys:
        set_cache(cache_key, keys)
    return keys

import re
import unicodedata

_YOUTH_OR_WOMEN_RE = re.compile(
    r"\b(u17|u18|u19|u20|u21|u23|17|18|19|20|21|23|youth|junior|juniors|reserve|reserves|women|woman|fem|feminine|ladies|w)\b"
)


def _norm_team(name: str) -> str:
    s = unicodedata.normalize("NFKD", (name or "").lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    stop = {"fc", "cf", "sc", "ac", "as", "sv", "afc", "rc", "cd", "ud", "sd", "fk", "sk", "bc", "club"}
    tokens = [t for t in s.split() if t and t not in stop]
    return " ".join(tokens)


def _team_tags(norm_name: str) -> set:
    return set(_YOUTH_OR_WOMEN_RE.findall(norm_name))


def _find_live_info(home: str, away: str, live_list: list):
    nh, na = _norm_team(home), _norm_team(away)
    th, ta = _team_tags(nh), _team_tags(na)

    for lv in live_list:
        lh, la = lv["nh"], lv["na"]
        if th != _team_tags(lh) or ta != _team_tags(la):
            continue
        if nh == lh and na == la:
            return lv
    return None

@app.get("/api/available-leagues")
async def available_leagues(days: int = 1):
    """Liste GRATUITE (0 crédit) des championnats qui ont des matchs prévus."""
    from datetime import datetime, timezone, timedelta
    if not ODDS_API_KEY:
        return {"leagues": []}

    cache_key = f"avail_leagues_v2_{days}"
    cached = get_cache(cache_key, ttl_seconds=3600)
    if cached is not None:
        return {"leagues": cached}

    now = datetime.now(timezone.utc)
    limit = (now + timedelta(days=days)).replace(hour=23, minute=59, second=59) if days < 7 else None
    result = []

    async with httpx.AsyncClient(timeout=15.0) as client:
        # 0 crédit : liste des sports actifs
        s_resp = await client.get(
            f"{ODDS_API_BASE}/sports",
            params={"apiKey": ODDS_API_KEY},
        )
        if s_resp.status_code != 200:
            return {"leagues": []}
        active = [
            s for s in s_resp.json()
            if s.get("active") and not s.get("has_outrights")
        ]

        # 0 crédit : compte les matchs par championnat sur la période
        for sp in active:
            key = sp["key"]
            try:
                e_resp = await client.get(
                    f"{ODDS_API_BASE}/sports/{key}/events",
                    params={"apiKey": ODDS_API_KEY},
                )
                if e_resp.status_code != 200:
                    continue
                events = e_resp.json()
                count = 0
                for ev in events:
                    ct = ev.get("commence_time")
                    if not ct:
                        continue
                    dt = datetime.fromisoformat(ct.replace("Z", "+00:00"))
                    if (now - timedelta(hours=2)) <= dt and (limit is None or dt <= limit):
                        count += 1
                if count > 0:
                    result.append({
                        "key": key,
                        "title": sp.get("title", key),
                        "group": sp.get("group", ""),
                        "count": count,
                    })
            except Exception:
                continue

    result.sort(key=lambda x: (-x["count"], x["group"], x["title"]))
    if result:
        set_cache(cache_key, result)
    return {"leagues": result}
@app.get("/api/sync-all")
  async def sync_all(days: int = 7, leagues: str = "", markets: str = "h2h", totals_leagues: str = "", btts_leagues: str = "", include_form: bool = True):
    if not ODDS_API_KEY:
        return []
    totals_set = {x.strip() for x in totals_leagues.split(",") if x.strip()}
    btts_set = {x.strip() for x in btts_leagues.split(",") if x.strip()}
    # 1. Cotes réelles Betclic / 1xBet sur tous les sports actifs (cache 20 min)
    raw_events = []
    async with httpx.AsyncClient(timeout=15.0) as client:
        selected = [x.strip() for x in leagues.split(",") if x.strip()][:8]
        sport_keys = selected if selected else await fetch_active_sports(client)
        for sport_key in sport_keys:
            req_mkts = ["h2h"]
            if sport_key in totals_set or "totals" in markets:
                req_mkts.append("totals")
            if sport_key in btts_set or "btts" in markets:
                req_mkts.append("btts")
            mkt_str = ",".join(dict.fromkeys(req_mkts))

            sp_cache_key = f"the_odds_sp_{sport_key}_{mkt_str}"
            sp_events = get_cache(sp_cache_key, ttl_seconds=43200)
            if sp_events is None:
                sp_events = []
                try:
                    resp = await client.get(
                        f"{ODDS_API_BASE}/sports/{sport_key}/odds",
                        params={
                            "apiKey": ODDS_API_KEY,
                            "regions": "eu",
                            
                             "markets": mkt_str,
                            "oddsFormat": "decimal",
                        },
                       )
                    if resp.status_code != 200 and mkt_str != "h2h":
                        if "totals" in req_mkts:
                            resp = await client.get(
                                f"{ODDS_API_BASE}/sports/{sport_key}/odds",
                                params={
                                    "apiKey": ODDS_API_KEY,
                                    "regions": "eu",
                                    "bookmakers": "betclic_fr,onexbet",
                                    "markets": "h2h,totals",
                                    "oddsFormat": "decimal",
                                },
                            )
                        if resp.status_code != 200:
                            resp = await client.get(
                                f"{ODDS_API_BASE}/sports/{sport_key}/odds",
                                params={
                                    "apiKey": ODDS_API_KEY,
                                    "regions": "eu",
                                    "bookmakers": "betclic_fr,onexbet",
                                    "markets": "h2h",
                                    "oddsFormat": "decimal",
                                },
                            ) 
                        if resp.status_code == 200:
                            for ev in resp.json():
                                ev["_sport_key"] = sport_key
                                sp_events.append(ev)
                except Exception:
                    pass
                set_cache(sp_cache_key, sp_events)
            raw_events.extend(sp_events)

    # 2. Scores et minutes en direct (Football via API-Football)
    live_list = []
    try:
        live_matches = await get_matches(mode="live", timezone=DEFAULT_TIMEZONE)
        for item in live_matches:
            r = (
                item.model_dump()
                if hasattr(item, "model_dump")
                else (item.dict() if hasattr(item, "dict") else dict(item))
            )
            if not r.get("is_live"):
                continue
            live_list.append({
                "nh": _norm_team(r.get("home_team") or ""),
                "na": _norm_team(r.get("away_team") or ""),
                "minute": int(r.get("elapsed_minute") or 0),
                "scoreHome": int(r.get("home_goals") or 0),
                "scoreAway": int(r.get("away_goals") or 0),
                "finished": r.get("status_short") in ("FT", "AET", "PEN"),
            })
    except Exception:
        live_list = []

        formatted = []
    allowed_goal_lines = {0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5}
    async with httpx.AsyncClient(timeout=15.0) as form_client:
        forms_map: Dict[str, Optional[Dict[str, Any]]] = {}
        if include_form and APIFOOTBALL_KEY:
            soccer_teams = sorted({
                t
                for ev in raw_events
                if (ev.get("_sport_key") or "").startswith("soccer_")
                for t in ((ev.get("home_team") or "").strip(), (ev.get("away_team") or "").strip())
                if t
            })
            sem = asyncio.Semaphore(6)

            async def _fetch_one(team_name: str):
                async with sem:
                    return team_name, await fetch_team_form(form_client, team_name)

            if soccer_teams:
                results = await asyncio.gather(*(_fetch_one(t) for t in soccer_teams), return_exceptions=True)
                for item in results:
                    if isinstance(item, tuple):
                        forms_map[item[0]] = item[1]
        for ev in raw_events:
            home = ev.get("home_team") or ""
            away = ev.get("away_team") or ""
            sport_key = ev.get("_sport_key") or ""
            sport_name = _sport_label(sport_key)
            is_soccer = sport_key.startswith("soccer_")

            live_info = _find_live_info(home, away, live_list) if is_soccer else None
            is_live = live_info is not None and not live_info["finished"]
            minute = live_info["minute"] if live_info else 0
            home_goals = live_info["scoreHome"] if live_info else 0
            away_goals = live_info["scoreAway"] if live_info else 0
            total_goals = home_goals + away_goals
            finished = live_info["finished"] if live_info else False

            if is_soccer and is_live and minute > 90:
                continue

            home_form = forms_map.get(home.strip()) if is_soccer else None
            away_form = forms_map.get(away.strip()) if is_soccer else None

            by_bk: Dict[str, Dict[str, float]] = {}
            for bk in ev.get("bookmakers", []):
                bk_key = bk.get("key", "")
                if bk_key not in ("betclic_fr", "onexbet"):
                    continue
                target = "betclic" if bk_key == "betclic_fr" else "onexbet"
                parsed: Dict[str, float] = {}

                for mkt in bk.get("markets", []):
                    if mkt.get("key") == "h2h":
                        for out in mkt.get("outcomes", []):
                            name = (out.get("name") or "").lower().strip()
                            price = float(out.get("price") or 0)
                            if price <= 1.0:
                                continue
                            if name == home.lower().strip():
                                parsed["1"] = price
                            elif name == away.lower().strip():
                                parsed["2"] = price
                            else:
                                parsed["X"] = price
                    elif mkt.get("key") == "totals":
                        for out in mkt.get("outcomes", []):
                            price = float(out.get("price") or 0)
                            point = out.get("point")
                            name = (out.get("name") or "").lower().strip()
                            if price <= 1.0 or point is None:
                                continue
                            if is_soccer:
                                if float(point) in allowed_goal_lines:
                                    if name == "over":
                                        parsed[f"O{point}"] = price
                                    elif name == "under":
                                        parsed[f"U{point}"] = price
                            else:
                                tag = "O" if name == "over" else "U"
                                parsed[f"{tag}{point}"] = price
                    elif mkt.get("key") == "btts" and is_soccer:
                        for out in mkt.get("outcomes", []):
                            name = (out.get("name") or "").lower().strip()
                            price = float(out.get("price") or 0)
                            if price > 1.0:
                                if name in ("yes", "oui"):
                                    parsed["BTTS"] = price
                                elif name in ("no", "non"):
                                    parsed["BTTS_N"] = price

                if is_soccer:
                    if "1" in parsed and "X" in parsed:
                        parsed["1X"] = round(1.0 / (1.0 / parsed["1"] + 1.0 / parsed["X"]), 2)
                    if "2" in parsed and "X" in parsed:
                        parsed["X2"] = round(1.0 / (1.0 / parsed["2"] + 1.0 / parsed["X"]), 2)
                    if "1" in parsed and "2" in parsed:
                        parsed["12"] = round(1.0 / (1.0 / parsed["1"] + 1.0 / parsed["2"]), 2)

                if parsed:
                    by_bk[target] = parsed

            if not by_bk:
                continue

            all_codes = sorted(set(by_bk.get("betclic", {}).keys()) | set(by_bk.get("onexbet", {}).keys()))
            mkts = []
            for code in all_codes:
                if is_soccer and is_live:
                    if code.startswith(("O", "U")):
                        try:
                            if total_goals >= float(code[1:]):
                                continue
                        except Exception:
                            pass

                bc = by_bk.get("betclic", {}).get(code)
                ox = by_bk.get("onexbet", {}).get(code)
                if bc is None and ox is None:
                    continue

                prices = [p for p in (bc, ox) if p and p > 1.0]
                if not prices:
                    continue
                base_prob = (sum(1.0 / p for p in prices) / len(prices)) * 95.0
                final_prob = _adjust_prob_with_form(base_prob, code, home_form, away_form) if is_soccer else round(min(97.0, base_prob), 1)

                mkts.append({"code": code, "label": None, "betclic": bc, "onexbet": ox, "prob": final_prob})

            if not mkts:
                continue

            formatted.append({
                "id": ev.get("id"),
                "sport": sport_name,
                "leagueName": ev.get("sport_title") or sport_key,
                "leagueCountry": "",
                "home": home,
                "away": away,
                "homeForm": home_form["form"] if home_form else None,
                "awayForm": away_form["form"] if away_form else None,
                "kickoff": ev.get("commence_time"),
                "isLive": is_live,
                "finished": finished,
                "minute": minute,
                "scoreHome": home_goals,
                "scoreAway": away_goals,
                "markets": mkts,
            })

    return formatted
