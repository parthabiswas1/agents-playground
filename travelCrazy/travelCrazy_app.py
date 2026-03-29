# travelCrazy_app.py
# ------------------------------------------------------------
# travelCrazy: Hotel Chatbot (voice+text) with live prices & maps
# ------------------------------------------------------------
# NEW in this version:
# - Aditi avatar (image, typing badge, speaking pulse)
# - Conversational flow (progressive questions) + LLM phrasing
# - Aditi now speaks BOTH prompts and replies via macOS TTS
# - Built‑in mic capture (audio_recorder_streamlit) + Whisper STT
# - Map triggers: free‑text like "how far to Old Town?" shows route
# - Streamlit import guards + CLI fallback + self tests remain
# ------------------------------------------------------------

from __future__ import annotations
import os
import io
import sys
import re
import json
import time
import math
import base64
import sqlite3
import tempfile
import subprocess
import wave
from datetime import date
from typing import List, Dict, Any, Optional, Tuple

# ---------------- Dependency guards ----------------
try:
    from dotenv import load_dotenv  # type: ignore
except Exception:  # pragma: no cover
    def load_dotenv(*_, **__):
        return False

try:
    from tenacity import retry, stop_after_attempt, wait_exponential_jitter  # type: ignore
except Exception:  # pragma: no cover
    def retry(*args, **kwargs):
        def deco(fn):
            return fn
        return deco
    def stop_after_attempt(*args, **kwargs):
        return None
    def wait_exponential_jitter(*args, **kwargs):
        return None

import requests  # HTTP

# Detect optional deps without importing globally
HAS_STREAMLIT = False
try:
    import importlib
    importlib.import_module("streamlit")
    HAS_STREAMLIT = True
except Exception:
    HAS_STREAMLIT = False

HAS_FOLIUM = False
try:
    importlib.import_module("folium")
    importlib.import_module("streamlit_folium")
    HAS_FOLIUM = True
except Exception:
    HAS_FOLIUM = False

HAS_GEOPY = False
try:
    importlib.import_module("geopy")
    HAS_GEOPY = True
except Exception:
    HAS_GEOPY = False

HAS_OPENAI = False
try:
    importlib.import_module("openai")
    HAS_OPENAI = True
except Exception:
    HAS_OPENAI = False

HAS_AUDIOREC = False
try:
    import importlib
    audio_rec_mod = importlib.import_module("audio_recorder_streamlit")
    from audio_recorder_streamlit import audio_recorder  # type: ignore
    HAS_AUDIOREC = True
except Exception:
    HAS_AUDIOREC = False

# ---------------- Env & App config ----------------
load_dotenv()
APP_NAME = os.getenv("APP_NAME", "travelCrazy")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
RAPIDAPI_KEY   = os.getenv("RAPIDAPI_KEY")
RAPIDAPI_HOST  = os.getenv("RAPIDAPI_HOST")  # e.g., booking-data.p.rapidapi.com
RAPIDAPI_HOTELS_PATH = os.getenv("RAPIDAPI_HOTELS_PATH", "/v1/hotels/search")
AMADEUS_API_KEY    = os.getenv("AMADEUS_API_KEY")
AMADEUS_API_SECRET = os.getenv("AMADEUS_API_SECRET")

DEFAULT_CURRENCY = "USD"
DATE_FMT = "%m/%d/%Y"
DB_PATH = os.getenv("DB_PATH", f"{APP_NAME.lower()}_memory.db")

# ---------------- Utilities ----------------

def speak_mac(text: str) -> Optional[bytes]:
    """Use macOS 'say' to synthesize speech and return WAV bytes.
    If unavailable, return None silently.
    """
    try:
        with tempfile.TemporaryDirectory() as td:
            aiff = os.path.join(td, "out.aiff")
            wav  = os.path.join(td, "out.wav")
            safe_text = text.replace("'", " ")
            subprocess.run(["say", "-o", aiff, "--data-format=LEI16@22050", safe_text], check=True)
            subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16", aiff, wav], check=True)
            with open(wav, "rb") as f:
                return f.read()
    except Exception:
        return None
    return None


def wav_duration_seconds(wav_bytes: bytes) -> float:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return 2.0


def nights_between(check_in: date, check_out: date) -> int:
    return max((check_out - check_in).days, 0)


def estimate_taxes_and_fees(subtotal_usd: float, adults: int, nights: int) -> List[Dict[str, Any]]:
    pct = 0.12
    tourist_pppn = 2.0
    return [
        {"label": "Estimated taxes/fees (12%)", "amount": round(subtotal_usd * pct, 2)},
        {"label": "Estimated local tourist tax", "amount": round(adults * nights * tourist_pppn, 2)},
    ]

# ---------------- Memory (SQLite) ----------------

def init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            hotel_id TEXT,
            hotel_name TEXT,
            verdict TEXT,
            note TEXT,
            ts DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit(); conn.close()


def save_feedback(hotel_id: str, hotel_name: str, verdict: str, note: str = "") -> None:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO feedback (hotel_id, hotel_name, verdict, note) VALUES (?, ?, ?, ?)",
        (hotel_id, hotel_name, verdict, note)
    )
    conn.commit(); conn.close()


def get_feedback(hotel_id: str) -> List[Dict[str, Any]]:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT verdict, note, ts FROM feedback WHERE hotel_id = ? ORDER BY ts DESC", (hotel_id,))
    rows = cur.fetchall(); conn.close()
    return [{"verdict": r[0], "note": r[1], "ts": r[2]} for r in rows]

# ---------------- LLM helper (optional) ----------------
USE_LLM = bool(OPENAI_API_KEY) and HAS_OPENAI

@retry(stop=stop_after_attempt(3), wait=wait_exponential_jitter(initial=0.5, max=6))
def llm_ask(prompt: str) -> str:
    if not USE_LLM:
        return prompt
    import openai  # type: ignore
    openai.api_key = OPENAI_API_KEY
    messages = [
        {"role": "system", "content": "You are Aditi, a warm, supportive travel assistant. Keep replies short, friendly, and helpful."},
        {"role": "user", "content": prompt}
    ]
    resp = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        max_tokens=120,
        temperature=0.6,
    )
    return resp.choices[0].message.content.strip()

# ---------------- STT (Whisper API) ----------------
@retry(stop=stop_after_attempt(3), wait=wait_exponential_jitter(initial=0.5, max=6))
def transcribe_audio(file_bytes: bytes, filename: str = "audio.wav") -> Optional[str]:
    if not (OPENAI_API_KEY and HAS_OPENAI):
        return None
    import openai  # type: ignore
    openai.api_key = OPENAI_API_KEY
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(delete=False, suffix=os.path.splitext(filename)[1] or ".wav") as tmp:
        tmp.write(file_bytes); tmp.flush(); tmp_path = tmp.name
    with open(tmp_path, "rb") as f:
        transcript = openai.audio.transcriptions.create(model="whisper-1", file=f)
    try: os.remove(tmp_path)
    except Exception: pass
    return transcript.text if hasattr(transcript, "text") else str(transcript)

# ---------------- Geocoding + Routing ----------------

def geocode_place(name: str) -> Optional[Tuple[float, float]]:
    if not HAS_GEOPY: return None
    from geopy.geocoders import Nominatim  # type: ignore
    _geocoder = Nominatim(user_agent=f"{APP_NAME}-app")
    try:
        loc = _geocoder.geocode(name, timeout=10)
    except Exception:
        return None
    if not loc: return None
    return (loc.latitude, loc.longitude)

@retry(stop=stop_after_attempt(3), wait=wait_exponential_jitter(initial=0.5, max=6))
def osrm_route(start_lat: float, start_lon: float, end_lat: float, end_lon: float, profile: str = "walking") -> Optional[Dict[str, Any]]:
    base = "https://router.project-osrm.org/route/v1"
    url = f"{base}/{profile}/{start_lon},{start_lat};{end_lon},{end_lat}?overview=full&geometries=geojson"
    try:
        r = requests.get(url, timeout=15)
    except Exception:
        return None
    if r.status_code != 200:
        return None
    return r.json()

def draw_map_streamlit(st, hotel: Dict[str, Any], dest_name: Optional[str] = None) -> None:
    if not HAS_FOLIUM:
        st.info("Maps are unavailable (folium not installed in this environment).")
        return
    import folium  # type: ignore
    from streamlit_folium import st_folium  # type: ignore
    lat, lon = hotel.get("lat"), hotel.get("lon")
    if lat is None or lon is None:
        st.info("No coordinates for this property.")
        return
    m = folium.Map(location=[lat, lon], zoom_start=15)
    folium.Marker([lat, lon], tooltip=hotel.get("name", "Hotel"), popup=hotel.get("address", "")).add_to(m)
    if dest_name:
        dest = geocode_place(dest_name)
        if dest:
            dlat, dlon = dest
            folium.Marker([dlat, dlon], tooltip=dest_name, icon=folium.Icon(color="green")).add_to(m)
            route = osrm_route(lat, lon, dlat, dlon, profile="walking")
            if route and route.get("routes"):
                coords = route["routes"][0]["geometry"]["coordinates"]
                folium.PolyLine([(y, x) for x, y in coords], weight=4).add_to(m)
                dist_m = route["routes"][0].get("distance", 0)
                dur_s  = route["routes"][0].get("duration", 0)
                st.caption(f"~{dist_m/1000:.2f} km, ~{int(dur_s/60)} min (OSRM demo)")
        else:
            st.info("Could not geocode the destination/attraction.")
    st_folium(m, width=750, height=500)

# ---------------- Hotel adapters ----------------

@retry(stop=stop_after_attempt(3), wait=wait_exponential_jitter(initial=0.5, max=6))
def booking_search(city: str, country: str, checkin: date, checkout: date, adults: int, currency: str = DEFAULT_CURRENCY) -> List[Dict[str, Any]]:
    if not (RAPIDAPI_KEY and RAPIDAPI_HOST):
        return []
    headers = {"x-rapidapi-key": RAPIDAPI_KEY, "x-rapidapi-host": RAPIDAPI_HOST}
    url = f"https://{RAPIDAPI_HOST}{RAPIDAPI_HOTELS_PATH}"
    params = {
        "city": city,
        "country": country,
        "check_in": checkin.strftime("%Y-%m-%d"),
        "check_out": checkout.strftime("%Y-%m-%d"),
        "adults": adults,
        "currency": currency,
        "order_by": "price",
        "page": 1,
    }
    try:
        r = requests.get(url, headers=headers, params=params, timeout=25)
    except Exception:
        return []
    if r.status_code != 200:
        return []
    data = r.json() if "application/json" in r.headers.get("content-type", "") else {}
    items = data.get("results") or data.get("data") or data.get("hotels") or data.get("properties") or []
    results: List[Dict[str, Any]] = []
    for i in items:
        hid = i.get("hotel_id") or i.get("property_id") or i.get("id") or i.get("hotelId") or str(i)[:32]
        name = i.get("name") or i.get("property_name") or "Property"
        addr = i.get("address") or i.get("address1") or i.get("location") or ""
        lat  = i.get("latitude") or i.get("lat")
        lon  = i.get("longitude") or i.get("lng")
        img  = i.get("max_photo_url") or i.get("image_url") or i.get("photo_url")
        curr = i.get("currency") or currency
        per_night = None
        if i.get("price_per_night"):
            per_night = float(i["price_per_night"])  # type: ignore
        elif i.get("price"):
            try: per_night = float(i["price"])  # type: ignore
            except Exception: per_night = None
        elif i.get("price_breakdown", {}).get("gross_price"):
            per_night = float(i["price_breakdown"]["gross_price"])  # type: ignore
        tax_items: List[Dict[str, Any]] = []
        if isinstance(i.get("taxes"), list):
            for t in i["taxes"]:
                label = t.get("label") or t.get("type") or "tax"
                amt = float(t.get("amount", 0.0))
                tax_items.append({"label": label, "amount": amt})
        results.append({
            "id": str(hid), "name": name, "address": addr, "lat": lat, "lon": lon, "image": img,
            "currency": curr, "price_per_night": per_night or 0.0, "tax_items": tax_items,
        })
    return results

@retry(stop=stop_after_attempt(3), wait=wait_exponential_jitter(initial=0.5, max=6))
def amadeus_token() -> Optional[str]:
    if not (AMADEUS_API_KEY and AMADEUS_API_SECRET):
        return None
    url = "https://test.api.amadeus.com/v1/security/oauth2/token"
    data = {"grant_type": "client_credentials", "client_id": AMADEUS_API_KEY, "client_secret": AMADEUS_API_SECRET}
    try: r = requests.post(url, data=data, timeout=15)
    except Exception: return None
    if r.status_code != 200: return None
    return r.json().get("access_token")

@retry(stop=stop_after_attempt(3), wait=wait_exponential_jitter(initial=0.5, max=6))
def amadeus_hotel_offers(lat: float, lon: float, radius_km: int, checkin: date, checkout: date, adults: int, currency: str = DEFAULT_CURRENCY) -> List[Dict[str, Any]]:
    token = amadeus_token()
    if not token: return []
    url = "https://test.api.amadeus.com/v2/shopping/hotel-offers"
    params = {
        "latitude": lat, "longitude": lon, "radius": radius_km, "radiusUnit": "KM",
        "adults": adults, "checkInDate": checkin.strftime("%Y-%m-%d"), "checkOutDate": checkout.strftime("%Y-%m-%d"),
        "currency": currency, "bestRateOnly": "true", "view": "LIGHT",
    }
    headers = {"Authorization": f"Bearer {token}"}
    try: r = requests.get(url, headers=headers, params=params, timeout=20)
    except Exception: return []
    if r.status_code != 200: return []
    data = r.json(); results: List[Dict[str, Any]] = []
    for item in data.get("data", []):
        hotel = item.get("hotel", {}); offer = (item.get("offers") or [{}])[0]
        price = offer.get("price", {}); taxes = price.get("taxes") or []
        n = max(1, nights_between(checkin, checkout))
        try: total_val = float(price.get("total", 0.0))
        except Exception: total_val = 0.0
        per_night = total_val / n
        results.append({
            "id": hotel.get("hotelId") or hotel.get("dupeId") or hotel.get("chainCode") or str(hotel),
            "name": hotel.get("name", "Property"),
            "address": (hotel.get("address") or {}).get("lines", [""])[0],
            "lat": (hotel.get("geoCode") or {}).get("latitude"),
            "lon": (hotel.get("geoCode") or {}).get("longitude"),
            "image": None,
            "currency": price.get("currency", currency),
            "price_per_night": per_night,
            "tax_items": [{"label": t.get("description", {}).get("text", "tax"), "amount": float(t.get("amount", 0.0))} for t in taxes],
        })
    return results

# ---------------- Demo data ----------------
DEMO: List[Dict[str, Any]] = [
    {"id": "demo1", "name": "Sea Breeze Hvar", "address": "Ul. Kroz Burak 2, Hvar", "lat": 43.172, "lon": 16.441,
     "image": "https://images.unsplash.com/photo-1501117716987-c8e33fb9f75b", "currency": DEFAULT_CURRENCY,
     "price_per_night": 98.0, "tax_items": []},
    {"id": "demo2", "name": "Old Town Steps Apartment", "address": "Trg Sv. Stjepana, Hvar", "lat": 43.1729, "lon": 16.4424,
     "image": "https://images.unsplash.com/photo-1542314831-068cd1dbfeeb", "currency": DEFAULT_CURRENCY,
     "price_per_night": 85.0, "tax_items": []},
]

# ---------------- Search + merge ----------------

def run_search(city: str, country: str, checkin: date, checkout: date, adults: int, currency: str) -> List[Dict[str, Any]]:
    results = booking_search(city, country, checkin, checkout, adults, currency)
    if len(results) < 5 and HAS_GEOPY:
        coords = geocode_place(f"{city}, {country}")
        if coords:
            lat, lon = coords
            more = amadeus_hotel_offers(lat, lon, radius_km=5, checkin=checkin, checkout=checkout, adults=adults, currency=currency)
            seen = {(r.get("name"), r.get("lat"), r.get("lon")) for r in results}
            for m in more:
                key = (m.get("name"), m.get("lat"), m.get("lon"))
                if key not in seen:
                    results.append(m); seen.add(key)
    if not results:
        results = list(DEMO)
    results = [r for r in results if r.get("price_per_night") is not None]
    results.sort(key=lambda x: x.get("price_per_night", 1e9))
    return results

# ---------------- Conversational helpers (Aditi) ----------------

# Avatar helpers
AVATAR_DEFAULT = os.getenv("ADITI_AVATAR", "assets/aditi.png")

def _img_tag_from_bytes(b: bytes) -> str:
    encoded = base64.b64encode(b).decode("ascii")
    return f'<img src="data:image/jpeg;base64,{encoded}" alt="Aditi" />'

def _load_avatar_bytes(session) -> bytes:
    if "aditi_avatar_bytes" in session:
        return session["aditi_avatar_bytes"]
    try:
        with open(AVATAR_DEFAULT, "rb") as f:
            return f.read()
    except Exception:
        # 1x1 transparent PNG
        return base64.b64decode(
            b"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAoMBgV3c5c8AAAAASUVORK5CYII="
        )

# Typing/speaking state + chat store

def start_speaking(session, duration_sec: float):
    session["aditi_speak_until"] = time.time() + max(0.5, duration_sec)

def is_speaking(session) -> bool:
    return time.time() < session.get("aditi_speak_until", 0)

def set_typing(session, on: bool):
    session["aditi_typing"] = bool(on)

def is_typing(session) -> bool:
    return bool(session.get("aditi_typing", False))

def init_state(session):
    session.setdefault("stage", "greet")
    session.setdefault("currency", DEFAULT_CURRENCY)
    session.setdefault("city", "")
    session.setdefault("country", "")
    session.setdefault("near_landmark", "")
    session.setdefault("checkin", date.today())
    session.setdefault("checkout", date.today())
    session.setdefault("adults", 2)
    session.setdefault("results", [])
    session.setdefault("page", 0)
    session.setdefault("selected_idx", 0)
    session.setdefault("map_query", None)
    session.setdefault("chat", [])  # list of {role: "assistant"|"user", text: str}
    session.setdefault("last_prompt", "")

MAP_KEYWORDS = re.compile(r"\b(how\s+far|distance|route|map|nearest)\b", re.I)

def parse_map_intent(text: str) -> Optional[str]:
    if not text or not MAP_KEYWORDS.search(text):
        return None
    t = text.strip()
    m = re.search(r"to\s+([\w\s,'/-]{2,})\??$", t, re.I)
    if m:
        return m.group(1).strip()
    if re.search(r"old\s*town", t, re.I):
        return "Old Town"
    return None

def next_question(session) -> str:
    if session["stage"] == "greet":
        session["stage"] = "ask_destination"
        return "Hi! I'm Aditi. Where would you like to go? (city & country)"
    if not session["city"] or not session["country"]:
        return "Please tell me the city and country (e.g., 'Hvar, Croatia')."
    if not (session["checkin"] and session["checkout"]):
        return "What dates are you thinking? (check‑in and check‑out)"
    if not session["adults"]:
        return "How many adults are traveling?"
    if session["near_landmark"] == "":
        return "Do you want to be near the Old Town or another landmark? (optional)"
    return "Great! Shall I search now?"


def parse_user_message(session, text: str):
    t = (text or "").strip()
    if not t:
        return
    dest = parse_map_intent(t)
    if dest:
        session["map_query"] = dest
        return
    stg = session["stage"]
    if stg in ("greet", "ask_destination"):
        if "," in t:
            parts = [p.strip() for p in t.split(",")]
            if len(parts) >= 2:
                session["city"], session["country"] = parts[0], parts[1]
        else:
            session["city"] = t
        session["stage"] = "dates"
        return
    if stg == "dates":
        session["stage"] = "adults"
        return
    if stg == "adults":
        try:
            session["adults"] = max(1, int(t.split()[0]))
        except Exception:
            pass
        session["stage"] = "landmark"
        return
    if stg == "landmark":
        session["near_landmark"] = t
        session["stage"] = "ready"
        return

# ---------------- Streamlit UI ----------------

def main_streamlit() -> None:  # pragma: no cover
    import streamlit as st  # local import

    st.set_page_config(page_title=f"{APP_NAME} — Hotel Chatbot", page_icon="🧭", layout="wide")
    init_db(); init_state(st.session_state)

    # Aditi avatar styles
    st.markdown(
        """
        <style>
        .aditi-wrap{display:flex;align-items:center;gap:.75rem;margin:.25rem 0 1rem 0}
        .aditi{width:64px;height:64px;border-radius:50%;background:#141b34;overflow:hidden;position:relative;
               box-shadow:0 6px 20px rgba(0,0,0,.35);border:1px solid rgba(255,255,255,.15)}
        .aditi img{width:100%;height:100%;object-fit:cover}
        .pulse::after{content:"";position:absolute;inset:-6px;border-radius:50%;border:2px solid #6ea8ff;
                       opacity:.85;animation:pulse 1.2s infinite ease-out}
        @keyframes pulse{0%{transform:scale(.9);opacity:.85}100%{transform:scale(1.2);opacity:0}}
        .badge{font:600 12px/1.2 system-ui,-apple-system; color:#cfe1ff; opacity:.95; background:rgba(110,168,255,.15);
               border:1px solid rgba(110,168,255,.35); padding:.25rem .5rem; border-radius:999px}
        .bubble{padding:.6rem .8rem;border-radius:14px;margin:.2rem 0;}
        .user{background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.15)}
        .assistant{background:rgba(110,168,255,.12); border:1px solid rgba(110,168,255,.35)}
        </style>
        """,
        unsafe_allow_html=True,
    )

    def aditi_say(text: str):
        """Speak + display assistant message and animate avatar."""
        if not text:
            return
        # Add to chat history
        st.session_state["chat"].append({"role": "assistant", "text": text})
        # LLM style tweak (optional)
        say_text = llm_ask(text) if USE_LLM else text
        audio_bytes = speak_mac(say_text)
        if audio_bytes:
            start_speaking(st.session_state, wav_duration_seconds(audio_bytes))
        # Re-render avatar with pulse
        avatar_bytes = _load_avatar_bytes(st.session_state)
        clazz = "aditi" + (" pulse" if is_speaking(st.session_state) else "")
        st.markdown(f'<div class="aditi-wrap"><div class="{clazz}">{_img_tag_from_bytes(avatar_bytes)}</div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="bubble assistant">{say_text}</div>', unsafe_allow_html=True)
        if audio_bytes:
            st.audio(audio_bytes, format="audio/wav")

    # Sidebar controls
    with st.sidebar:
        st.header("Your trip")
        st.session_state["currency"] = st.selectbox("Currency", ["USD", "EUR", "INR", "GBP"], index=0)
        st.session_state["city"] = st.text_input("City", st.session_state.get("city", ""))
        st.session_state["country"] = st.text_input("Country", st.session_state.get("country", ""))
        colA, colB = st.columns(2)
        with colA:
            st.session_state["checkin"] = st.date_input("Check‑in", st.session_state["checkin"]) 
        with colB:
            st.session_state["checkout"] = st.date_input("Check‑out", st.session_state["checkout"]) 
        st.session_state["adults"] = st.number_input("Adults", min_value=1, max_value=10, value=st.session_state["adults"]) 
        st.session_state["near_landmark"] = st.text_input("Near Old Town or landmark? (optional)", st.session_state.get("near_landmark", ""))

        st.divider()
        st.subheader("Voice")
        # Built-in mic capture (if the component is installed)
        mic_bytes = None
        if HAS_AUDIOREC:
            st.caption("Record a short message and release the button to stop.")
            mic_bytes = audio_recorder(text="🎙️ Click to record / release to stop", pause_threshold=2.0, sample_rate=44100)
            if mic_bytes:
                st.audio(mic_bytes, format="audio/wav")
                if st.button("Transcribe & send"):
                    txt = transcribe_audio(mic_bytes, "mic.wav")
                    if txt:
                        st.success(f"Transcribed: {txt}")
                        st.session_state["chat"].append({"role": "user", "text": txt})
                        parse_user_message(st.session_state, txt)
                        # Aditi reply
                        reply = next_question(st.session_state)
                        aditi_say(reply)
                        st.session_state["last_prompt"] = reply
                        st.experimental_rerun()
                    else:
                        st.error("Could not transcribe (no API key or error).")
        else:
            st.caption("Install optional mic widget: `pip install audio-recorder-streamlit`")

        up = st.file_uploader("…or upload a voice note (wav/mp3/m4a)", type=["wav","mp3","m4a"], key="voice")
        if up is not None and st.button("Transcribe file"):
            txt = transcribe_audio(up.read(), up.name)
            if txt:
                st.success(f"Transcribed: {txt}")
                st.session_state["chat"].append({"role": "user", "text": txt})
                parse_user_message(st.session_state, txt)
                reply = next_question(st.session_state)
                aditi_say(reply)
                st.session_state["last_prompt"] = reply
                st.experimental_rerun()
            else:
                st.error("Could not transcribe (no API key or error).")

        st.divider(); st.subheader("Avatar (Aditi)")
        av = st.file_uploader("Upload Aditi's photo (JPG/PNG)", type=["jpg","jpeg","png"], key="up_aditi")
        if av: st.session_state["aditi_avatar_bytes"] = av.read()

    # Render Aditi avatar + typing/speaking state
    avatar_bytes = _load_avatar_bytes(st.session_state)
    clazz = "aditi" + (" pulse" if is_speaking(st.session_state) else "")
    badge_html = '<span class="badge">Aditi is typing…</span>' if is_typing(st.session_state) else ""
    st.markdown(f'<div class="aditi-wrap"><div class="{clazz}">{_img_tag_from_bytes(avatar_bytes)}</div>{badge_html}</div>', unsafe_allow_html=True)

    st.title(f"{APP_NAME} 🧭")
    st.caption("Modern, friendly hotel finder — voice + text, maps, live prices (where available).")

    # --- Chat transcript ---
    for msg in st.session_state["chat"][-50:]:
        css = "assistant" if msg["role"] == "assistant" else "user"
        st.markdown(f'<div class="bubble {css}"><b>{"Aditi" if css=="assistant" else "You"}:</b> {msg["text"]}</div>', unsafe_allow_html=True)

    # Aditi opening prompt (speak once per unique prompt)
    prompt = next_question(st.session_state)
    if prompt != st.session_state.get("last_prompt"):
        aditi_say(prompt)
        st.session_state["last_prompt"] = prompt

    # User reply box
    user_text = st.text_input("Type your message", key="user_text")
    col_send, col_search = st.columns([1,1])
    with col_send:
        if st.button("Send") and user_text.strip():
            st.session_state["chat"].append({"role": "user", "text": user_text})
            parse_user_message(st.session_state, user_text)
            reply = next_question(st.session_state)
            aditi_say(reply)
            st.session_state["last_prompt"] = reply
            st.experimental_rerun()
    with col_search:
        if st.button("Search now"):
            st.session_state["stage"] = "ready"
            # Provide a verbal acknowledgement
            aditi_say("Okay! I’ll search for places that fit your plans.")

    # Execute search when ready
    s = st.session_state
    if s["stage"] == "ready" and s["city"] and s["country"] and s["checkin"] and s["checkout"]:
        with st.spinner("Searching live rates…"):
            s["results"] = run_search(s["city"], s["country"], s["checkin"], s["checkout"], s["adults"], s["currency"]) 
            s["page"] = 0
        aditi_say("Here are some options. I can map routes to landmarks if you want.")

    # Results + selection + map triggers
    if s.get("results"):
        st.divider(); st.subheader("Results")
        names = [r.get("name", f"Hotel {i}") for i, r in enumerate(s["results"])][:20]
        s["selected_idx"] = st.selectbox("Select a property for map/distance queries", list(range(len(names))),
                                          format_func=lambda i: names[i], index=min(s.get("selected_idx",0), len(names)-1))
        start = s["page"] * 10
        page_items = s["results"][start:start+10]
        for idx, h in enumerate(page_items):
            with st.container(border=True):
                cols = st.columns([2,3])
                with cols[0]:
                    if h.get("image"): st.image(h["image"], use_column_width=True)
                    fb1, fb2 = st.columns(2)
                    if fb1.button("👍 Good", key=f"good_{h['id']}"):
                        save_feedback(h["id"], h.get("name", ""), "good", ""); st.success("Noted — we'll remember you like this property.")
                    if fb2.button("👎 Not good", key=f"bad_{h['id']}"):
                        note = st.text_input("Why not? (optional)", key=f"note_{h['id']}")
                        save_feedback(h["id"], h.get("name", ""), "bad", note); st.warning("Thanks — we'll remind you next time.")
                with cols[1]:
                    st.subheader(h.get("name", "Property")); st.write(h.get("address", ""))
                    n = nights_between(s["checkin"], s["checkout"])
                    per = float(h.get("price_per_night") or 0.0)
                    subtotal = per * n
                    tax_items = h.get("tax_items") or estimate_taxes_and_fees(subtotal, s["adults"], n)
                    total = subtotal + sum(t.get("amount", 0.0) for t in tax_items)
                    st.markdown(f"**Rate:** {s['currency']} {per:,.2f} / night × {n} nights = {s['currency']} {subtotal:,.2f}")
                    st.markdown("**Taxes & fees:**")
                    for t in tax_items:
                        st.markdown(f"- {t['label']}: {s['currency']} {t['amount']:,.2f}")
                    st.markdown(f"**Grand total:** {s['currency']} {total:,.2f}")
                    with st.expander("Show on map / route to attraction"):
                        dest = st.text_input("Attraction or landmark (e.g., Old Town Hvar)", key=f"dest_{h['id']}")
                        if st.button("Show map", key=f"map_{h['id']}"):
                            draw_map_streamlit(st, h, dest_name=dest or None)
        if len(s["results"]) > start+10:
            if st.button("Show more"): s["page"] += 1; st.experimental_rerun()

        # Automatic map trigger from chat
        if s.get("map_query"):
            sel = s.get("selected_idx", 0)
            if 0 <= sel < len(s["results"]):
                st.info(f"Showing route to: {s['map_query']}")
                draw_map_streamlit(st, s["results"][sel], dest_name=s["map_query"]) 
                aditi_say(f"That’s the walking route to {s['map_query']}. Want anything closer?")
                s["map_query"] = None
            else:
                st.warning("Please select a property first (top of results).")

    st.markdown("---")
    st.caption("Routing uses OSRM demo; geocoding uses OpenStreetMap Nominatim — be gentle and expect rate limits. Prices shown are from providers and/or estimates for taxes/fees.")

# ---------------- CLI fallback ----------------

def main_cli(args: List[str]) -> int:
    print(f"{APP_NAME} — CLI fallback (Streamlit not installed).\n")
    init_db()
    city = os.getenv("TC_CITY", "Hvar"); country = os.getenv("TC_COUNTRY", "Croatia")
    currency = os.getenv("TC_CURRENCY", DEFAULT_CURRENCY); adults = int(os.getenv("TC_ADULTS", "2"))
    today = date.today(); checkin = today; checkout = today
    print(f"Searching for: city={city}, country={country}, adults={adults}, currency={currency}")
    results = run_search(city, country, checkin, checkout, adults, currency)
    if not results:
        print("No results (even demo).\n"); return 1
    print("Top results (up to 5):")
    for h in results[:5]:
        per = float(h.get("price_per_night") or 0.0)
        n = nights_between(checkin, checkout)
        subtotal = per * n
        tax_items = h.get("tax_items") or estimate_taxes_and_fees(subtotal, adults, n)
        total = subtotal + sum(t.get("amount", 0.0) for t in tax_items)
        print(f"- {h.get('name')} — {h.get('address','')} | {currency} {per:.2f}/night → total {currency} {total:.2f}")
    print("\n(Install Streamlit to see the full UI: `pip install streamlit`).\n"); return 0

# ---------------- Self tests ----------------

def _self_tests() -> None:
    print("Running self-tests…")
    d1 = date(2025, 1, 1); d2 = date(2025, 1, 5)
    assert nights_between(d1, d2) == 4, "nights_between should be 4"
    items = estimate_taxes_and_fees(100.0, adults=2, nights=3)
    assert len(items) == 2, "two line items expected"
    est_total = sum(x["amount"] for x in items)
    assert abs(est_total - 24.0) < 1e-6, "estimate math mismatch"
    assert parse_map_intent("how far to old town?") is not None, "map intent not detected"
    assert parse_map_intent("show map to airport") in ("airport", "Airport"), "destination parse failed"
    res = run_search("Hvar", "Croatia", date(2025,1,1), date(2025,1,2), 2, "USD")
    assert isinstance(res, list) and len(res) >= 1, "run_search should fallback to DEMO"
    print("All tests passed ✔\n")

# ---------------- Entrypoint ----------------
if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_tests(); sys.exit(0)
    if "--cli" in sys.argv or not HAS_STREAMLIT:
        sys.exit(main_cli(sys.argv))
    try:
        main_streamlit()
    except Exception as e:  # pragma: no cover
        print("Failed to start Streamlit UI; falling back to CLI.")
        print(f"Reason: {e}\n"); sys.exit(main_cli(sys.argv))
