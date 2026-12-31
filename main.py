import os
import time
import math
import re
import asyncio
import unicodedata
from datetime import datetime, timedelta, timezone as dt_timezone
from typing import List, Optional, Literal, Dict, Any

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
    version="2.5.1",
    description="Analyse statistique Live & Pré-Match (Loi de Poisson, Forme des 5 derniers matchs, +EV, Vérification auto des résultats + stats réelles par marché, Lignes de buts 0.5 à 6.5 + BTTS Oui/Non)"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_CACHE: Dict[str, Dict[str, Any]] = {}


def get_cache(key: str, ttl_seconds: int) -> Optional[Any]:
    entry = _CACHE.get(key)
    if entry and (time.time() - entry["ts"] < ttl_seconds):
        return entry["data"]
    return None


def set_cache(key: str, data: Any) -> None:
    _CACHE[key] = {"ts": time.time(), "data": data}


# ==============================================================================
# 1. MODÈLES DE DONNÉES (PYDANTIC)
# ==============================================================================

class MarketOption(BaseModel):
    market_code: str
    label: str
    bookmaker_odds: float
    model_prob: float
    fair_odds: float
    ev_percent: float
    confidence_score: int


class AnalyzedMatch(BaseModel):
    fixture_id: int
    league_name: str
    league_country: str
    kickoff_utc: str
    local_day_label: str
    local_time_label: str
    status_short: str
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


class CheckLegItem(BaseModel):
    ticketId: str
    legIdx: int
    title: str
    code: Optional[str] = ""
    sport: Optional[str] = "Football"
    date: Optional[str] = None


class CheckResultsRequest(BaseModel):
    legs: List[CheckLegItem]


# ==============================================================================
# 2. MOTEUR MATHÉMATIQUE : LOI DE POISSON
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

    p_home_win = p_draw = p_away_win = 0.0
    p_over_15 = p_over_25 = p_under_35 = p_btts = 0.0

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
        est_15_odds = raw_odds.get("NEXT_15", round(min(3.5, max(1.30, (1.0 / max(0.25, p_goal_next_15)) * 0.94)), 2))
        candidates.append(("NEXT_15", "But dans les 15 prochaines min (Live)", p_goal_next_15, est_15_odds))

    markets: List[MarketOption] = []
    for code, label, prob, bk_odds in candidates:
        prob = min(0.96, max(0.03, prob))
        fair_odds = round(1.0 / prob, 2)
        if bk_odds <= 1.01:
            bk_odds = round(max(1.12, fair_odds * 0.94), 2)

        ev = ((prob * bk_odds) - 1.0) * 100.0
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
# 3. CONNECTEURS API & ANALYSE DES 5 DERNIERS MATCHS
# ==============================================================================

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
            return None
        matches = f_resp.json().get("response", [])
        if not matches:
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
        return None


async def fetch_fixture_stats(client: httpx.AsyncClient, fixture_id: int) -> Optional[Dict[str, Any]]:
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


def _adjust_prob_with_form(base_prob: float, code: str, home_form: Optional[Dict], away_form: Optional[Dict]) -> float:
    if not home_form or not away_form:
        return base_prob
    diff = home_form["ppg"] - away_form["ppg"]
    total_goals_avg = (home_form["gf_avg"] + home_form["ga_avg"] + away_form["gf_avg"] + away_form["ga_avg"]) / 2.0

    adj = 0.0
    if code == "1":
        adj = diff * 2.8
    elif code == "2":
        adj = -diff * 2.8
    elif code == "1X":
        adj = max(-6.0, min(6.0, diff * 1.8))
    elif code == "X2":
        adj = max(-6.0, min(6.0, -diff * 1.8))
    elif code == "O1.5":
        adj = (total_goals_avg - 2.3) * 3.0
    elif code == "O2.5":
        adj = (total_goals_avg - 2.6) * 3.5
    elif code == "U2.5":
        adj = (2.6 - total_goals_avg) * 3.5
    elif code == "U3.5":
        adj = (3.2 - total_goals_avg) * 2.5

    return round(min(97.0, max(5.0, base_prob + adj)), 1)


async def fetch_api_football_fixtures(mode: str, timezone: str) -> List[Dict[str, Any]]:
    if not APIFOOTBALL_KEY:
        raise HTTPException(status_code=500, detail="Clé APIFOOTBALL_KEY manquante")

    headers = {"x-apisports-key": APIFOOTBALL_KEY}
    fixtures: List[Dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=15.0) as client:
        if mode == "live":
            cache_key = "af_live"
            cached = get_cache(cache_key, ttl_seconds=60)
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
    if c == "BTTS_N":
        ok = (home_goals == 0 or away_goals == 0)
        return ("WON" if ok else "LOST"), f"2 équipes marquent : {'Non' if ok else 'Oui'} ({home_goals}-{away_goals})"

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


# ==============================================================================
# 4. ENDPOINTS API
# ==============================================================================

@app.get("/health")
async def health_check():
    return {
        "status": "online",
        "apifootball_configured": bool(APIFOOTBALL_KEY),
        "odds_api_configured": bool(ODDS_API_KEY),
        "timezone": DEFAULT_TIMEZONE,
    }


@app.get("/api/debug-form")
async def debug_form(team: str = "Arsenal"):
    if not APIFOOTBALL_KEY:
        return {"ok": False, "reason": "APIFOOTBALL_KEY vide"}
    headers = {"x-apisports-key": APIFOOTBALL_KEY}
    async with httpx.AsyncClient(timeout=15.0) as client:
        s_resp = await client.get(f"{APIFOOTBALL_BASE}/status", headers=headers)
        t_resp = await client.get(f"{APIFOOTBALL_BASE}/teams", headers=headers, params={"search": team})
        t_json = t_resp.json() if t_resp.status_code == 200 else {}
        t_list = t_json.get("response", [])
        team_id = t_list[0].get("team", {}).get("id") if t_list else None
        f_info = None
        if team_id:
            f_resp = await client.get(
                f"{APIFOOTBALL_BASE}/fixtures",
                headers=headers,
                params={"team": team_id, "last": 5, "status": "FT-AET-PEN"}
            )
            f_json = f_resp.json() if f_resp.status_code == 200 else {}
            f_info = {
                "http": f_resp.status_code,
                "errors": f_json.get("errors"),
                "count": len(f_json.get("response", [])),
            }
        return {
            "team_query": team,
            "status_http": s_resp.status_code,
            "account_status": s_resp.json() if s_resp.status_code == 200 else s_resp.text,
            "teams_http": t_resp.status_code,
            "teams_errors": t_json.get("errors"),
            "teams_found": len(t_list),
            "team_id": team_id,
            "fixtures": f_info,
        }
                        continue
                    day_data = resp.json().get("response", [])
                    set_cache(cache_key, day_data)
                except Exception:
                    continue

            for item in day_data:
                fx = item.get("fixture", {})
                st = fx.get("status", {}).get("short", "")
                if st not in finished_statuses:
                    continue
                teams = item.get("teams", {})
                goals = item.get("goals", {})
                ht = (item.get("score") or {}).get("halftime") or {}
                gh = goals.get("home")
                ga = goals.get("away")
                if gh is None or ga is None:
                    continue
                finished_matches.append({
                    "fixture_id": fx.get("id"),
                    "nh": _norm_team(teams.get("home", {}).get("name") or ""),
                    "na": _norm_team(teams.get("away", {}).get("name") or ""),
                    "gh": int(gh),
                    "ga": int(ga),
                    "ht_h": int(ht["home"]) if ht.get("home") is not None else None,
                    "ht_a": int(ht["away"]) if ht.get("away") is not None else None,
                })

        results = []
        for leg in req.legs:
            if (leg.sport or "Football") != "Football":
                continue
            parts = re.split(r"\s+vs\s+", leg.title or "", flags=re.IGNORECASE)
            if len(parts) != 2:
                continue
            nh = _norm_team(parts[0])
            na = _norm_team(parts[1])
            match_found = None
            for fm in finished_matches:
                if (nh == fm["nh"] and na == fm["na"]) or (
                    (nh in fm["nh"] or fm["nh"] in nh) and (na in fm["na"] or fm["na"] in na)
                ):
                    match_found = fm
                    break
            if not match_found:
                continue

            code_up = (leg.code or "").upper().strip()
            stats_data = None
            stat_prefixes = ("COR_", "CARD_", "YEL_", "RED_", "SOT_", "SHOT_", "OFF_", "FOUL_", "SAVE_")
            if code_up.startswith(stat_prefixes) and match_found.get("fixture_id"):
                stats_data = await fetch_fixture_stats(client, match_found["fixture_id"])

            verdict, actual_stat = _evaluate_pick_with_stat(
                code_up,
                match_found["gh"],
                match_found["ga"],
                ht_home=match_found["ht_h"],
                ht_away=match_found["ht_a"],
                stats=stats_data,
            )
            if verdict:
                results.append({
                    "ticketId": leg.ticketId,
                    "legIdx": leg.legIdx,
                    "result": verdict,
                    "score": f"{match_found['gh']}-{match_found['ga']}",
                    "actualStat": actual_stat,
                })

    return {"results": results, "checked": len(req.legs), "updated": len(results)}


SUPPORTED_SPORT_PREFIXES = (
    "soccer_", "tennis_", "basketball_", "volleyball_", "icehockey_",
    "handball_", "rugby", "americanfootball_", "baseball_", "mma_", "boxing_",
)


def _sport_label(sport_key: str) -> str:
    sk = (sport_key or "").lower()
    if sk.startswith("soccer_"): return "Football"
    if sk.startswith("tennis_"): return "Tennis"
    if sk.startswith("basketball_"): return "Basketball"
    if sk.startswith("volleyball_"): return "Volleyball"
    if sk.startswith("icehockey_"): return "Hockey"
    if sk.startswith("handball_"): return "Handball"
    if sk.startswith("rugby"): return "Rugby"
    if sk.startswith("americanfootball_"): return "Football US"
    if sk.startswith("baseball_"): return "Baseball"
    if sk.startswith(("mma_", "boxing_")): return "Combat"
    return "Autre"


async def fetch_active_sports(client: httpx.AsyncClient) -> List[str]:
    cache_key = "the_odds_active_sports_v1"
    cached = get_cache(cache_key, ttl_seconds=21600)
    if cached is not None:
        return cached

    keys: List[str] = []
    try:
        resp = await client.get(f"{ODDS_API_BASE}/sports", params={"apiKey": ODDS_API_KEY})
        if resp.status_code == 200:
            for sp in resp.json():
                k = sp.get("key", "")
                if sp.get("active") and k.startswith(SUPPORTED_SPORT_PREFIXES):
                    keys.append(k)
    except Exception:
        keys = []

    keys = keys[:12]
    if keys:
        set_cache(cache_key, keys)
    return keys


_YOUTH_OR_WOMEN_RE = re.compile(
    r"\b(u17|u18|u19|u20|u21|u23|17|18|19|20|21|23|youth|junior|juniors|reserve|reserves|women|woman|fem|feminine|ladies|w)\b"
)


def _norm_team(name: str) -> str:
    s = unicodedata.normalize("NFKD", (name or "").lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    stop = {"fc", "cf", "sc", "ac", "as", "sv", "afc", "rc", "cd", "ud", "sd", "fk", "sk", "bc", "club"}
    return " ".join(t for t in s.split() if t and t not in stop)


def _team_tags(norm_name: str) -> set:
    return set(_YOUTH_OR_WOMEN_RE.findall(norm_name))


def _find_live_info(home: str, away: str, live_list: list):
    nh, na = _norm_team(home), _norm_team(away)
    th, ta = _team_tags(nh), _team_tags(na)
    for lv in live_list:
        if th != _team_tags(lv["nh"]) or ta != _team_tags(lv["na"]):
            continue
        if nh == lv["nh"] and na == lv["na"]:
            return lv
    return None


@app.get("/api/available-leagues")
async def available_leagues(days: int = 7):
    if not ODDS_API_KEY:
        return {"leagues": []}

    cache_key = f"avail_leagues_v2_{days}"
    cached = get_cache(cache_key, ttl_seconds=1800)
    if cached is not None:
        return {"leagues": cached}

    now = datetime.now(dt_timezone.utc)
    limit = (now + timedelta(days=days)).replace(hour=23, minute=59, second=59) if days < 7 else None
    result = []

    async with httpx.AsyncClient(timeout=15.0) as client:
        s_resp = await client.get(f"{ODDS_API_BASE}/sports", params={"apiKey": ODDS_API_KEY})
        if s_resp.status_code != 200:
            return {"leagues": []}
        active = [s for s in s_resp.json() if s.get("active") and not s.get("has_outrights")]

        for sp in active:
            key = sp["key"]
            try:
                e_resp = await client.get(f"{ODDS_API_BASE}/sports/{key}/events", params={"apiKey": ODDS_API_KEY})
                if e_resp.status_code != 200:
                    continue
                count = 0
                for ev in e_resp.json():
                    ct = ev.get("commence_time")
                    if not ct:
                        continue
                    dt = datetime.fromisoformat(ct.replace("Z", "+00:00"))
                    if dt < (now - timedelta(hours=2)):
                        continue
                    if limit is not None and dt > limit:
                        continue
                    count += 1
                if count > 0:
                    result.append({"key": key, "title": sp.get("title", key), "group": sp.get("group", ""), "count": count})
            except Exception:
                continue

    result.sort(key=lambda x: (-x["count"], x["group"], x["title"]))
    if result:
        set_cache(cache_key, result)
    return {"leagues": result}


@app.get("/api/sync-all")
async def sync_all(
    days: int = 7,
    leagues: str = "",
    markets: str = "h2h",
    totals_leagues: str = "",
    btts_leagues: str = "",
    include_form: bool = True,
):
    if not ODDS_API_KEY:
        return []

    totals_set = {x.strip() for x in totals_leagues.split(",") if x.strip()}
    btts_set = {x.strip() for x in btts_leagues.split(",") if x.strip()}

    raw_events = []
    async with httpx.AsyncClient(timeout=15.0) as client:
        selected = [x.strip() for x in leagues.split(",") if x.strip()]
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
                            "bookmakers": "betclic_fr,onexbet",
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
                if sp_events:
                    set_cache(sp_cache_key, sp_events)
            raw_events.extend(sp_events)

    live_list = []
    if APIFOOTBALL_KEY:
        try:
            raw_live = await fetch_api_football_fixtures("live", DEFAULT_TIMEZONE)
            live_statuses = {"1H", "HT", "2H", "ET", "P", "BT", "LIVE"}
            for item in raw_live:
                fx = item.get("fixture", {})
                teams = item.get("teams", {})
                goals = item.get("goals", {})
                st = fx.get("status", {}).get("short", "")
                if st not in live_statuses and st not in ("FT", "AET", "PEN"):
                    continue
                live_list.append({
                    "nh": _norm_team(teams.get("home", {}).get("name") or ""),
                    "na": _norm_team(teams.get("away", {}).get("name") or ""),
                    "minute": int(fx.get("status", {}).get("elapsed") or 0),
                    "scoreHome": int(goals.get("home") or 0),
                    "scoreAway": int(goals.get("away") or 0),
                    "finished": st in ("FT", "AET", "PEN"),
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
            sem = asyncio.Semaphore(2)

            async def _fetch_one(team_name: str):
                async with sem:
                    await asyncio.sleep(0.15)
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
