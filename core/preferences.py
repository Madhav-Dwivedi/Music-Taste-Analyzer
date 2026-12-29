"""User preferences, cloud LLM API keys, feedback memory, URL sanitization, and hardware probing."""

import ipaddress
import os
import re
import subprocess
import urllib.parse
from datetime import datetime, timezone

import config
from core.io_utils import (
    atomic_write_json,
    get_file_lock,
    get_openvino_devices,
    load_json_safe,
)
from core.playlist_utils import (
    get_track_fingerprint,
    is_valid_spotify_id,
    normalize_avoid_list,
)

DEFAULT_BUILTIN_PRESETS = {
    "Gym Mode": {
        "builtin": True,
        "avoid_artists": [],
        "avoid_genres": ["ambient", "sleep", "classical"],
        "flow_mode": "warmup_peak_cooldown",
        "size": 35,
        "fast": True,
        "local_only": False,
        "clean_only": False,
        "deep_cuts": False,
        "prompt_hint": "135+ BPM high energy workout hype",
    },
    "Deep Focus": {
        "builtin": True,
        "avoid_artists": [],
        "avoid_genres": ["metal", "punk", "trap"],
        "flow_mode": "chill_descent",
        "size": 40,
        "fast": True,
        "local_only": False,
        "clean_only": True,
        "deep_cuts": False,
        "prompt_hint": "calm ambient lo-fi electronic study focus",
    },
    "Pure Discovery": {
        "builtin": True,
        "avoid_artists": [],
        "avoid_genres": [],
        "flow_mode": "harmonic",
        "size": 30,
        "fast": False,
        "local_only": False,
        "clean_only": False,
        "deep_cuts": True,
        "prompt_hint": "all new underground hidden gems matching my taste",
    },
    "Nostalgia Mode": {
        "builtin": True,
        "avoid_artists": [],
        "avoid_genres": [],
        "flow_mode": "mmr",
        "size": 30,
        "fast": True,
        "local_only": True,
        "clean_only": False,
        "deep_cuts": False,
        "prompt_hint": "2000s 2010s nostalgic favorites from my library",
    },
}

DEFAULT_AUTOMATION_SETTINGS = {
    "enabled": False,
    "day_of_week": "FRI",
    "time": "08:00",
    "prompt": "Fresh weekly discovery matching my active taste",
    "size": 30,
    "flow_mode": "harmonic",
    "fast": True,
    "clean_only": False,
    "deep_cuts": False,
    "target_playlist_id": "",
    "target_playlist_name": "Weekly AI Discovery",
    "run_stage1_sync": True,
    "run_stage2_refresh": True,
    "last_run_at": None,
    "last_status": None,
}

_NVIDIA_GPU_CACHE = None


def load_user_preferences():
    """Load optional user_preferences.json overrides if present."""
    prefs_path = getattr(config, "USER_PREFS_FILE", os.path.join(config.BASE_DIR, "user_preferences.json"))
    data = load_json_safe(prefs_path, default={})
    return data if isinstance(data, dict) else {}


def get_spotify_client_id():
    """Resolve Spotify Client ID from environment, local .spotify_client_id file, or config."""
    env_cid = os.environ.get("SPOTIFY_CLIENT_ID", "").strip()
    if env_cid:
        return env_cid

    cid_file = os.path.join(config.BASE_DIR, ".spotify_client_id")
    if os.path.exists(cid_file):
        try:
            with open(cid_file, "r", encoding="utf-8") as f:
                file_cid = f.read().strip()
            if file_cid:
                return file_cid
        except OSError:
            pass

    cfg_cid = (getattr(config, "SPOTIFY_CLIENT_ID", None) or "").strip()
    return cfg_cid or None


def _clamp_pref_float(val, low, high, default):
    if isinstance(val, bool) or val is None:
        return default
    try:
        fval = float(val)
        if fval != fval or fval in (float("inf"), float("-inf")):
            return default
        return round(max(low, min(high, fval)), 4)
    except (TypeError, ValueError):
        return default


def _clamp_pref_int(val, low, high, default):
    if isinstance(val, bool) or val is None:
        return default
    try:
        return max(low, min(high, int(val)))
    except (TypeError, ValueError):
        return default


def _sanitize_presets(raw_presets):
    merged = {k: dict(v) for k, v in DEFAULT_BUILTIN_PRESETS.items()}
    if not isinstance(raw_presets, dict):
        return merged
    for name, cfg in raw_presets.items():
        clean_name = str(name or "").strip()[:60]
        if not clean_name or not isinstance(cfg, dict):
            continue
        merged[clean_name] = {
            "builtin": bool(clean_name in DEFAULT_BUILTIN_PRESETS and cfg.get("builtin", True)),
            "avoid_artists": normalize_avoid_list(cfg.get("avoid_artists")),
            "avoid_genres": normalize_avoid_list(cfg.get("avoid_genres")),
            "flow_mode": str(cfg.get("flow_mode") or "mmr"),
            "size": _clamp_pref_int(cfg.get("size"), 5, 100, 30),
            "fast": bool(cfg.get("fast", True)),
            "local_only": bool(cfg.get("local_only", False)),
            "clean_only": bool(cfg.get("clean_only", False)),
            "deep_cuts": bool(cfg.get("deep_cuts", False)),
            "prompt_hint": str(cfg.get("prompt_hint") or "").strip()[:240],
        }
    return merged


def _sanitize_automation(raw_auto, base=None):
    cur = dict(base or DEFAULT_AUTOMATION_SETTINGS)
    if not isinstance(raw_auto, dict):
        return cur
    if "enabled" in raw_auto:
        cur["enabled"] = bool(raw_auto["enabled"])
    valid_days = {"MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"}
    day_val = str(raw_auto.get("day_of_week") or cur["day_of_week"]).upper().strip()
    if day_val in valid_days:
        cur["day_of_week"] = day_val
    time_val = str(raw_auto.get("time") or cur["time"]).strip()
    if re.match(r"^(?:[01]\d|2[0-3]):[0-5]\d$", time_val):
        cur["time"] = time_val
    if "prompt" in raw_auto and isinstance(raw_auto["prompt"], str) and raw_auto["prompt"].strip():
        cur["prompt"] = raw_auto["prompt"].strip()[:300]
    if "size" in raw_auto:
        cur["size"] = _clamp_pref_int(raw_auto.get("size"), 5, 100, cur["size"])
    if "flow_mode" in raw_auto and isinstance(raw_auto["flow_mode"], str):
        cur["flow_mode"] = raw_auto["flow_mode"].strip() or "harmonic"
    for bkey in ("fast", "clean_only", "deep_cuts", "run_stage1_sync", "run_stage2_refresh"):
        if bkey in raw_auto and isinstance(raw_auto[bkey], bool):
            cur[bkey] = raw_auto[bkey]
    if "target_playlist_id" in raw_auto and raw_auto["target_playlist_id"] is not None:
        cur["target_playlist_id"] = str(raw_auto["target_playlist_id"]).strip()[:64]
    if "target_playlist_name" in raw_auto and isinstance(raw_auto["target_playlist_name"], str):
        cur["target_playlist_name"] = raw_auto["target_playlist_name"].strip()[:100] or "Weekly AI Discovery"
    if "last_run_at" in raw_auto:
        cur["last_run_at"] = raw_auto["last_run_at"]
    if "last_status" in raw_auto:
        cur["last_status"] = raw_auto["last_status"]
    return cur


def _sanitize_llm_url(raw_url, default=None):
    """Restrict local LLM base URLs to loopback or private RFC1918 LAN addresses (SSRF guard)."""
    fallback = str(default or getattr(config, "DEFAULT_OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
    val = str(raw_url or "").strip().rstrip("/")
    if not val or len(val) > 200:
        return fallback
    try:
        parsed = urllib.parse.urlparse(val)
    except ValueError:
        return fallback
    if parsed.scheme.lower() not in ("http", "https"):
        return fallback
    if parsed.username or parsed.password:
        return fallback
    if parsed.query or parsed.fragment:
        return fallback
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return fallback
    if host not in ("localhost", "::1", "127.0.0.1"):
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            return fallback
        if getattr(ip, "ipv4_mapped", None) is not None:
            ip = ip.ipv4_mapped
        if not (
            ip.is_loopback
            or (ip.is_private and not ip.is_link_local and not ip.is_unspecified and not ip.is_multicast)
        ):
            return fallback
    return val


def _valid_llm_model_keys():
    keys = {"auto"}
    for item in getattr(config, "LLM_MODEL_CATALOG", []) or []:
        if isinstance(item, dict) and item.get("key"):
            keys.add(str(item["key"]))
    return keys


def get_effective_preferences():
    """Return validated user preferences merged over config.py and module defaults."""
    prefs = {
        "penalized_artists": dict(getattr(config, "PENALIZED_ARTISTS", {}) or {}),
        "avoid_artists": normalize_avoid_list(getattr(config, "DEFAULT_AVOID_ARTISTS", [])),
        "avoid_genres": normalize_avoid_list(getattr(config, "DEFAULT_AVOID_GENRES", [])),
        "half_life_days": float(getattr(config, "EXTENDED_HISTORY_HALF_LIFE_DAYS", 120.0)),
        "skip_penalty_enabled": bool(getattr(config, "SKIP_PENALTY_ENABLED", True)),
        "max_liked_songs": int(getattr(config, "MAX_LIKED_SONGS", 500)),
        "default_playlist_size": int(getattr(config, "DEFAULT_PLAYLIST_SIZE", 30)),
        "default_fast_mode": False,
        "default_public_export": False,
        "sync_likes_to_spotify": False,
        "active_provider": getattr(config, "DEFAULT_ACTIVE_PROVIDER", "spotify"),
        "embed_backend": getattr(config, "DEFAULT_EMBED_BACKEND", "minilm"),
        "playlist_cooccurrence_weight": float(getattr(config, "DEFAULT_PLAYLIST_COOCCURRENCE_WEIGHT", 0.12)),
        "llm_backend": "openvino",
        "llm_model_key": "auto",
        "llm_device": "auto",
        "ollama_url": getattr(config, "DEFAULT_OLLAMA_URL", "http://127.0.0.1:11434"),
        "ollama_model": getattr(config, "DEFAULT_OLLAMA_MODEL", "qwen3:8b"),
        "cloud_model": "",
        "critic_depth": "auto",
        "cluster_labels": {},
        "presets": _sanitize_presets(None),
        "automation": dict(DEFAULT_AUTOMATION_SETTINGS),
    }
    return _apply_preference_updates(prefs, load_user_preferences())


def _apply_preference_updates(prefs, raw):
    """Apply the same validation when loading preferences and saving partial updates."""
    if not isinstance(raw, dict):
        return prefs

    if isinstance(raw.get("penalized_artists"), dict):
        merged_pen = {}
        for k, v in raw["penalized_artists"].items():
            clean_k = str(k or "").strip()
            if clean_k:
                merged_pen[clean_k] = _clamp_pref_float(v, 0.0, 2.0, 0.05)
        prefs["penalized_artists"] = merged_pen

    if "avoid_artists" in raw:
        prefs["avoid_artists"] = normalize_avoid_list(raw.get("avoid_artists"))
    if "avoid_genres" in raw:
        prefs["avoid_genres"] = normalize_avoid_list(raw.get("avoid_genres"))
    prefs["half_life_days"] = _clamp_pref_float(raw.get("half_life_days"), 7.0, 1825.0, prefs["half_life_days"])
    if isinstance(raw.get("skip_penalty_enabled"), bool):
        prefs["skip_penalty_enabled"] = raw["skip_penalty_enabled"]
    prefs["max_liked_songs"] = _clamp_pref_int(raw.get("max_liked_songs"), 50, 5000, prefs["max_liked_songs"])
    prefs["default_playlist_size"] = _clamp_pref_int(
        raw.get("default_playlist_size"), 5, 100, prefs["default_playlist_size"]
    )
    if isinstance(raw.get("default_fast_mode"), bool):
        prefs["default_fast_mode"] = raw["default_fast_mode"]
    if isinstance(raw.get("default_public_export"), bool):
        prefs["default_public_export"] = raw["default_public_export"]
    if isinstance(raw.get("sync_likes_to_spotify"), bool):
        prefs["sync_likes_to_spotify"] = raw["sync_likes_to_spotify"]
    if str(raw.get("active_provider") or "").strip().lower() in ("spotify", "ytmusic", "unified"):
        prefs["active_provider"] = str(raw["active_provider"]).strip().lower()
    if str(raw.get("embed_backend") or "").strip().lower() in ("minilm", "clap"):
        prefs["embed_backend"] = str(raw["embed_backend"]).strip().lower()
    if "playlist_cooccurrence_weight" in raw:
        prefs["playlist_cooccurrence_weight"] = _clamp_pref_float(
            raw.get("playlist_cooccurrence_weight"), 0.0, 0.35, prefs["playlist_cooccurrence_weight"]
        )
    valid_backends = ("openvino", "ollama", "openai_local", "gemini", "openai", "anthropic", "openrouter")
    if str(raw.get("llm_backend") or "").strip().lower() in valid_backends:
        prefs["llm_backend"] = str(raw["llm_backend"]).strip().lower()
    mkey = str(raw.get("llm_model_key") or "").strip()
    if mkey in _valid_llm_model_keys():
        prefs["llm_model_key"] = mkey
    dev_val = str(raw.get("llm_device") or "").strip()
    if dev_val.lower() == "auto":
        prefs["llm_device"] = "auto"
    elif dev_val.upper() in ("GPU", "CPU", "NPU"):
        prefs["llm_device"] = dev_val.upper()
    if "ollama_url" in raw:
        prefs["ollama_url"] = _sanitize_llm_url(raw.get("ollama_url"), default=prefs["ollama_url"])
    omodel = str(raw.get("ollama_model") or "").strip()[:120]
    if omodel:
        prefs["ollama_model"] = omodel
    if "cloud_model" in raw:
        prefs["cloud_model"] = str(raw.get("cloud_model") or "").strip()[:120]
    if "critic_depth" in raw:
        cdepth = str(raw.get("critic_depth") or "").strip().lower()
        if cdepth in ("auto", "0", "1", "2", "3"):
            prefs["critic_depth"] = cdepth
    if isinstance(raw.get("cluster_labels"), dict):
        prefs["cluster_labels"] = {
            str(k): str(v).strip()[:80]
            for k, v in raw["cluster_labels"].items()
            if str(v or "").strip()
        }
    if isinstance(raw.get("presets"), dict):
        prefs["presets"] = _sanitize_presets(raw.get("presets"))
    if isinstance(raw.get("automation"), dict):
        prefs["automation"] = _sanitize_automation(raw.get("automation"), base=prefs["automation"])
    return prefs


def save_user_preferences(updates):
    """Validate, merge, and atomically save user preferences to user_preferences.json."""
    prefs_path = getattr(config, "USER_PREFS_FILE", os.path.join(config.BASE_DIR, "user_preferences.json"))
    with get_file_lock(prefs_path):
        current = _apply_preference_updates(get_effective_preferences(), updates)
        atomic_write_json(prefs_path, current, indent=2)
        return current


def _cloud_provider_ids():
    providers = getattr(config, "CLOUD_LLM_PROVIDERS", {}) or {}
    return tuple(providers.keys()) or ("gemini", "openai", "anthropic", "openrouter")


def load_llm_api_keys():
    """Load optional cloud LLM API keys from local gitignored .llm_keys.json."""
    keys_path = getattr(config, "LLM_KEYS_FILE", os.path.join(config.BASE_DIR, ".llm_keys.json"))
    raw = load_json_safe(keys_path)
    if not isinstance(raw, dict):
        return {}
    allowed = set(_cloud_provider_ids())
    out = {}
    for k, v in raw.items():
        pk = str(k or "").strip().lower()
        if pk in allowed and isinstance(v, str) and v.strip():
            out[pk] = v.strip()
    return out


def save_llm_api_keys(updates):
    """Merge and atomically persist cloud LLM API keys to .llm_keys.json with 0o600 permissions."""
    keys_path = getattr(config, "LLM_KEYS_FILE", os.path.join(config.BASE_DIR, ".llm_keys.json"))
    with get_file_lock(keys_path):
        if not isinstance(updates, dict):
            return load_llm_api_keys()
        current = load_llm_api_keys()
        allowed = set(_cloud_provider_ids())
        for raw_k, raw_v in updates.items():
            pk = str(raw_k or "").strip().lower()
            if pk not in allowed:
                continue
            if raw_v is None:
                continue
            val = str(raw_v).strip()
            if not val:
                current.pop(pk, None)
            elif "..." not in val and val.lower() != "set":
                current[pk] = val[:512]
        atomic_write_json(keys_path, current, indent=2, mode=0o600)
        return current


def get_llm_api_key(provider):
    """Return configured API key for a cloud provider from .llm_keys.json or environment."""
    pk = str(provider or "").strip().lower()
    stored = load_llm_api_keys().get(pk, "")
    if stored:
        return stored
    providers = getattr(config, "CLOUD_LLM_PROVIDERS", {}) or {}
    env_var = str((providers.get(pk) or {}).get("env_var") or "").strip()
    if env_var:
        return str(os.environ.get(env_var, "") or "").strip()
    return ""


def _mask_secret(val):
    if not val:
        return ""
    if len(val) > 8:
        return f"{val[:4]}...{val[-4:]}"
    return "Set"


def get_masked_llm_keys():
    """Return non-secret masked status for every supported cloud LLM provider."""
    stored = load_llm_api_keys()
    providers = getattr(config, "CLOUD_LLM_PROVIDERS", {}) or {}
    out = {}
    for pk in _cloud_provider_ids():
        s_val = stored.get(pk, "")
        env_var = str((providers.get(pk) or {}).get("env_var") or "").strip()
        e_val = str(os.environ.get(env_var, "") or "").strip() if env_var else ""
        active_val = s_val or e_val
        source = "file" if s_val else ("env" if e_val else "")
        out[pk] = {
            "has_key": bool(active_val),
            "masked": _mask_secret(active_val),
            "source": source,
        }
    return out


def _feedback_path():
    return getattr(config, "USER_FEEDBACK_FILE", os.path.join(config.BASE_DIR, "user_feedback.json"))


def load_user_feedback():
    """Load liked and disliked track feedback dictionary."""
    raw = load_json_safe(_feedback_path(), default={})
    if not isinstance(raw, dict):
        raw = {}
    liked = raw.get("liked") if isinstance(raw.get("liked"), dict) else {}
    disliked = raw.get("disliked") if isinstance(raw.get("disliked"), dict) else {}
    return {"liked": liked, "disliked": disliked}


def save_user_feedback(data):
    """Atomically persist user track feedback dictionary."""
    path = _feedback_path()
    with get_file_lock(path):
        clean = {
            "liked": data.get("liked") if isinstance(data.get("liked"), dict) else {},
            "disliked": data.get("disliked") if isinstance(data.get("disliked"), dict) else {},
        }
        atomic_write_json(path, clean, indent=2)
        return clean


def record_track_feedback(track, rating):
    """Record 'like', 'dislike', or 'clear' feedback for a track."""
    if not isinstance(track, dict):
        raise ValueError("Track payload must be an object.")
    tid = str(track.get("id") or "").strip()
    name = str(track.get("name") or "").strip()
    artist = str(track.get("artist") or track.get("artists") or "").strip()
    fp = get_track_fingerprint(name, track.get("artist_list") or artist)
    key = tid or fp
    if not key:
        raise ValueError("Track requires an id or name/artist.")

    path = _feedback_path()
    with get_file_lock(path):
        fb = load_user_feedback()
        fb["liked"].pop(key, None)
        fb["disliked"].pop(key, None)
        if tid:
            fb["liked"].pop(tid, None)
            fb["disliked"].pop(tid, None)

        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        entry = {
            "id": tid,
            "name": name or "Unknown",
            "artist": artist or "Unknown",
            "fingerprint": fp,
            "updated_at": now_iso,
        }

        if rating == "like":
            fb["liked"][key] = entry
        elif rating == "dislike":
            fb["disliked"][key] = entry
        elif rating != "clear":
            raise ValueError(f"Invalid rating '{rating}'. Expected like, dislike, or clear.")

        return save_user_feedback(fb)


def get_ordered_disliked_ids():
    """Return disliked track IDs ordered deterministically (most recently updated first)."""
    fb = load_user_feedback()
    rows = []
    for key, rec in (fb.get("disliked") or {}).items():
        if not isinstance(rec, dict):
            continue
        tid = str(rec.get("id") or "").strip()
        if not tid and is_valid_spotify_id(str(key)):
            tid = str(key)
        if tid:
            rows.append((str(rec.get("updated_at") or ""), tid))
    rows.sort(key=lambda r: (r[0], r[1]), reverse=True)
    out = []
    seen = set()
    for _, tid in rows:
        if tid not in seen:
            seen.add(tid)
            out.append(tid)
    return out


def get_disliked_sets():
    """Return (disliked_ids, disliked_fingerprints) sets for instant filtering."""
    fb = load_user_feedback()
    ids = set()
    fps = set()
    for key, rec in (fb.get("disliked") or {}).items():
        if not isinstance(rec, dict):
            continue
        if rec.get("id"):
            ids.add(str(rec["id"]))
        elif is_valid_spotify_id(str(key)):
            ids.add(str(key))
        fp = rec.get("fingerprint") or get_track_fingerprint(rec.get("name", ""), rec.get("artist", ""))
        if fp:
            fps.add(fp)
    return ids, fps


def get_ordered_liked_ids():
    """Return liked track IDs ordered deterministically (most recently liked first)."""
    fb = load_user_feedback()
    rows = []
    for key, rec in (fb.get("liked") or {}).items():
        tid = ""
        updated_at = ""
        if isinstance(rec, dict):
            tid = str(rec.get("id") or "").strip()
            updated_at = str(rec.get("updated_at") or "")
        if not tid and is_valid_spotify_id(str(key)):
            tid = str(key)
        if tid:
            rows.append((updated_at, tid))
    rows.sort(key=lambda r: (r[0], r[1]), reverse=True)
    out = []
    seen = set()
    for _, tid in rows:
        if tid not in seen:
            seen.add(tid)
            out.append(tid)
    return out


def get_liked_ids():
    """Return set of liked track IDs."""
    return set(get_ordered_liked_ids())


def probe_nvidia_gpu():
    """Safely detect local NVIDIA GPU name & VRAM (GB) via nvidia-smi without shell=True."""
    global _NVIDIA_GPU_CACHE
    if _NVIDIA_GPU_CACHE is not None:
        return dict(_NVIDIA_GPU_CACHE)

    info = {"name": None, "vram_gb": None}
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            shell=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if parts and parts[0]:
                info["name"] = parts[0]
            if len(parts) > 1:
                try:
                    info["vram_gb"] = round(float(parts[1]) / 1024.0, 1)
                except ValueError:
                    pass
    except Exception:
        pass

    _NVIDIA_GPU_CACHE = dict(info)
    return info


def probe_ollama_server(base_url=None, timeout=0.8):
    """Check if a free local Ollama server is running and return available local model tags."""
    url = _sanitize_llm_url(base_url)
    try:
        import requests

        resp = requests.get(f"{url}/api/tags", timeout=timeout, allow_redirects=False)
        if resp.status_code == 200:
            data = resp.json() if resp.content else {}
            models = [
                str(m.get("name") or "").strip()
                for m in (data.get("models") or [])
                if isinstance(m, dict) and m.get("name")
            ]
            return {"running": True, "models": models, "base_url": url}
    except Exception:
        pass
    return {"running": False, "models": [], "base_url": url}


def recommend_tier_for_specs(
    ram_total_gb,
    nvidia_gpu_name=None,
    nvidia_vram_gb=None,
    openvino_devices=None,
    cpu_name="",
    ollama_running=False,
):
    """Recommend hardware tier, OpenVINO model key, and local Ollama CUDA model from machine specs."""
    ram = float(ram_total_gb or 16.0)
    vram = float(nvidia_vram_gb) if isinstance(nvidia_vram_gb, (int, float)) else 0.0
    ov_devs = [str(d).upper() for d in (openvino_devices or ["CPU"])]
    has_ov_gpu = any(d.startswith("GPU") for d in ov_devs)

    if ram < 12.0:
        tier = 1
        tier_label = "Tier 1 — Compact (8 GB+ RAM)"
        ov_key = "qwen3-1.7b-ov"
        ov_dev = "GPU" if has_ov_gpu else "CPU"
        ol_model = "qwen3:4b"
        advice = "Compact Qwen3-1.7B fits smoothly in <=12 GB RAM."
    elif ram < 24.0:
        tier = 2
        tier_label = "Tier 2 — Balanced Laptop (16 GB RAM)"
        ov_key = "qwen3-4b-ov"
        ov_dev = "GPU" if has_ov_gpu else "CPU"
        ol_model = "qwen3:4b"
        if vram >= 5.5 and nvidia_gpu_name:
            advice = (
                f"{nvidia_gpu_name} ({vram:.0f} GB VRAM) + {ram:.0f} GB RAM detected: "
                f"Qwen3-4B runs well on OpenVINO, or run Ollama GPU ({ol_model}) for max speed."
            )
        else:
            advice = (
                f"{ram:.0f} GB RAM system ({ov_dev} acceleration): Qwen3-4B INT4 (2.1 GB) "
                "delivers strong JSON adherence without heavy Windows memory swapping."
            )
    elif vram >= 7.5:
        tier = 4 if ram >= 30.0 else 3
        tier_label = "Tier 4 — Enthusiast (8 GB+ RTX / 32 GB RAM)" if tier == 4 else "Tier 3 — Performance (24–32 GB RAM)"
        ov_key = "qwen3-8b-ov"
        ov_dev = "GPU" if has_ov_gpu else "CPU"
        ol_model = "qwen3:8b"
        advice = (
            f"{nvidia_gpu_name or 'NVIDIA RTX'} ({vram:.0f} GB VRAM) + {ram:.0f} GB RAM detected! "
            "OpenVINO Qwen3-8B runs on CPU/iGPU out of the box, or install free local Ollama (qwen3:8b or gemma3:12b) to unleash your RTX CUDA cores at 40+ tok/s."
        )
    elif vram >= 5.0:
        tier = 3
        tier_label = "Tier 3 — Performance (6 GB RTX / 32 GB RAM)"
        ov_key = "qwen3-8b-ov"
        ov_dev = "GPU" if has_ov_gpu else "CPU"
        ol_model = "qwen3:8b"
        advice = (
            f"{nvidia_gpu_name or 'NVIDIA RTX'} ({vram:.0f} GB VRAM) + {ram:.0f} GB RAM detected! "
            "OpenVINO Qwen3-8B runs cleanly on your CPU/32 GB RAM, or run free local Ollama (qwen3:8b / qwen3:4b) on RTX CUDA for ultra-fast curation."
        )
    else:
        tier = 3
        tier_label = "Tier 3 — Performance (24–32 GB RAM)"
        ov_key = "qwen3-8b-ov"
        ov_dev = "GPU" if has_ov_gpu else "CPU"
        ol_model = "qwen3:8b"
        advice = (
            f"{ram:.0f} GB RAM detected ({cpu_name or ov_dev}): Qwen3-8B INT4 (4.6 GB) fits comfortably "
            "and provides much stronger genre/artist depth."
        )

    return {
        "recommended_tier": tier,
        "recommended_tier_label": tier_label,
        "recommended_model_key": ov_key,
        "recommended_ov_device": ov_dev,
        "recommended_backend": "ollama" if (ollama_running and vram >= 5.0) else "openvino",
        "recommended_ollama_model": ol_model,
        "advice": advice,
    }


def detect_hardware_profile(probe_ollama=False, ollama_url=None):
    """Detect CPU, RAM, OpenVINO devices, NVIDIA RTX GPU, and recommended LLM tier."""
    dev_info = get_openvino_devices()
    descs = dev_info.get("descriptions") or ["CPU"]
    cpu_name = str(descs[0]) if descs else "CPU"

    ram_total_gb = None
    ram_used_gb = None
    ram_percent = None
    cpu_percent = None
    psutil_ok = False
    try:
        import psutil

        psutil_ok = True
        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / (1024 ** 3), 1)
        ram_used_gb = round(vm.used / (1024 ** 3), 1)
        ram_percent = round(float(vm.percent), 1)
        cpu_percent = round(float(psutil.cpu_percent(interval=None)), 1)
    except ImportError:
        pass

    nv = probe_nvidia_gpu()
    eff_ollama_url = ollama_url or get_effective_preferences().get("ollama_url")
    ol = probe_ollama_server(eff_ollama_url) if probe_ollama else {
        "running": False,
        "models": [],
        "base_url": _sanitize_llm_url(eff_ollama_url),
    }

    rec = recommend_tier_for_specs(
        ram_total_gb=ram_total_gb if ram_total_gb is not None else 16.0,
        nvidia_gpu_name=nv.get("name"),
        nvidia_vram_gb=nv.get("vram_gb"),
        openvino_devices=dev_info.get("raw", ["CPU"]),
        cpu_name=cpu_name,
        ollama_running=bool(ol.get("running")),
    )

    return {
        "psutil_available": psutil_ok,
        "cpu_percent": cpu_percent,
        "cpu_cores": os.cpu_count() or 1,
        "cpu_name": cpu_name,
        "ram_used_gb": ram_used_gb,
        "ram_total_gb": ram_total_gb,
        "ram_percent": ram_percent,
        "silicon": ", ".join(descs),
        "openvino_devices": dev_info.get("raw", ["CPU"]),
        "nvidia_gpu_name": nv.get("name"),
        "nvidia_vram_gb": nv.get("vram_gb"),
        "ollama": ol,
        **rec,
    }
