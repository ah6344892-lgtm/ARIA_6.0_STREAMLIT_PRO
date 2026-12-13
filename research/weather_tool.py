"""
research/weather_tool.py
ARIA 6.0 Pro Real Weather Tool (inspired by Mark-LVIII).
Fetches real live weather numbers via OpenStreetMap Nominatim + Open-Meteo / MET Norway
instead of opening a generic search page.
"""

from typing import Dict

import requests

_HEADERS = {"User-Agent": "ARIA-Weather/6.0 (Personal Desktop Assistant)"}


def get_weather(city: str = "Taunsa, Pakistan") -> Dict:
    target = (city or "Taunsa, Pakistan").strip()
    try:
        geo = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": target, "format": "json", "limit": 1},
            headers=_HEADERS,
            timeout=8,
        )
        if geo.status_code != 200 or not geo.json():
            return {"ok": False, "error": f"Location '{target}' nahi mili."}
        loc = geo.json()[0]
        lat, lon = float(loc["lat"]), float(loc["lon"])
        display_name = str(loc.get("display_name") or target).split(",")[0]

        w_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m,weather_code",
                "timezone": "auto",
            },
            headers=_HEADERS,
            timeout=8,
        )
        if w_resp.status_code != 200:
            return {"ok": False, "error": f"Weather API HTTP {w_resp.status_code}"}
        cur = (w_resp.json().get("current") or {})
        temp = cur.get("temperature_2m")
        feels = cur.get("apparent_temperature")
        hum = cur.get("relative_humidity_2m")
        wind = cur.get("wind_speed_10m")
        summary = f"{display_name}: {temp}°C (feels like {feels}°C), Humidity {hum}%, Wind {wind} km/h"
        return {
            "ok": True,
            "location": display_name,
            "temperature_c": temp,
            "feels_like_c": feels,
            "humidity_percent": hum,
            "wind_kmh": wind,
            "summary": summary,
        }
    except Exception as exc:
        return {"ok": False, "error": f"Weather fetch error: {exc}"}
