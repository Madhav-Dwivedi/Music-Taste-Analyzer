"""Track fingerprinting, artist/genre matching, audio features, Camelot sequencing, archives, and unified profiles."""

import csv
import io
import math
import os
import random
import re
import unicodedata
from datetime import datetime, timezone

import config
from core.io_utils import atomic_write_json, load_json_safe

_SPOTIFY_ID_RE = re.compile(r"^[A-Za-z0-9]{22}$")
_SUFFIX_DASH_RE = re.compile(
    r"(?i)\s*-\s*(?:\d{4}\s+)?(?:live|remaster(?:ed)?|radio\s*edit|acoustic|version|mix|edit|mono|stereo|deluxe|instrumental|sped\s*up|slowed|bonus\s*track|single\s*version|from\b).*"
)
_SUFFIX_PAREN_RE = re.compile(
    r"(?i)\s*\((?:\d{4}\s+)?(?:live|remaster(?:ed)?|radio\s*edit|acoustic|version|mix|edit|feat\.|ft\.|with\b|instrumental|sped\s*up|slowed|bonus\s*track|single\s*version|from\b).*?\)"
)
_SUFFIX_BRACKET_RE = re.compile(
    r"(?i)\s*\[(?:\d{4}\s+)?(?:live|remaster(?:ed)?|radio\s*edit|acoustic|version|mix|edit|feat\.|ft\.|with\b|instrumental|sped\s*up|slowed|bonus\s*track|single\s*version|from\b).*?\]"
)
# Matches single artist names that legitimately contain a comma (e.g. "Tyler, The Creator", "Earth, Wind & Fire", "Sammy Davis, Jr.")
_COMMA_ARTIST_PREFIX_RE = re.compile(
    r"(?i)^([^,]+,\s*(?:the\s+[^,]+|jr\.?|sr\.?|inc\.?|ltd\.?|wind\s*&\s*fire))(?:\s*,|$)"
)
_ARCHIVE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,120}$")
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

_CAMELOT_MAJOR = {0: 8, 1: 3, 2: 10, 3: 5, 4: 12, 5: 7, 6: 2, 7: 9, 8: 4, 9: 11, 10: 6, 11: 1}
_CAMELOT_MINOR = {0: 5, 1: 12, 2: 7, 3: 2, 4: 9, 5: 4, 6: 11, 7: 6, 8: 1, 9: 8, 10: 3, 11: 10}

_YTM_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YTM_TYPED_ID_RE = re.compile(r"^yt:([A-Za-z0-9_-]{11})$")
_YTM_URL_RE = re.compile(r"(?:music\.youtube\.com|youtube\.com)/watch\?(?:[^#]*&)?v=([A-Za-z0-9_-]{11})")
_YOUTU_BE_RE = re.compile(r"youtu\.be/([A-Za-z0-9_-]{11})")

LEGACY_FALLBACK_AF = {
    "bpm": 120.0,
    "energy": 0.5,
    "danceability": 0.5,
    "valence": 0.5,
    "acousticness": 0.5,
}


def _is_finite_number(val):
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def is_valid_spotify_id(tid):
    """Return True if tid is a standard 22-character base62 Spotify ID."""
    return isinstance(tid, str) and bool(_SPOTIFY_ID_RE.match(tid))


def _normalize_text_for_fp(text):
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", str(text))
    without_marks = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    cleaned = re.sub(r"[^\w\s]", " ", without_marks)
    return re.sub(r"\s+", " ", cleaned).lower().strip()


def _extract_primary_artist(artists):
    if not artists:
        return "unknown"
    if isinstance(artists, str):
        s = artists.strip()
        if not s:
            return "unknown"
        m = _COMMA_ARTIST_PREFIX_RE.match(s)
        if m:
            return m.group(1).strip()
        parts = [p.strip() for p in s.split(",") if p.strip()]
        return parts[0] if parts else "unknown"
    if isinstance(artists, (list, tuple)):
        for item in artists:
            if isinstance(item, dict):
                name = (item.get("name") or "").strip()
                if name:
                    return name
            elif isinstance(item, str) and item.strip():
                return item.strip()
    return "unknown"


def get_track_fingerprint(name, artists):
    """Build a canonical deduplication key across extraction, vectorization, and discovery."""
    raw_name = str(name or "")
    clean_name = _SUFFIX_DASH_RE.sub("", raw_name)
    clean_name = _SUFFIX_PAREN_RE.sub("", clean_name)
    clean_name = _SUFFIX_BRACKET_RE.sub("", clean_name)

    norm_name = _normalize_text_for_fp(clean_name) or _normalize_text_for_fp(raw_name) or "unknown"
    primary_artist = _normalize_text_for_fp(_extract_primary_artist(artists)) or "unknown"
    return f"{norm_name}::{primary_artist}"


def parse_spotify_timestamp(ts_str):
    """Parse Spotify ISO-8601 or space-delimited UTC timestamps into a UTC-aware datetime."""
    if not ts_str or not isinstance(ts_str, str):
        return None
    s = ts_str.strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        if "T" in s:
            dt = datetime.fromisoformat(s)
        else:
            dt = None
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
                try:
                    dt = datetime.strptime(s, fmt)
                    break
                except ValueError:
                    dt = None
            if dt is None:
                dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return dt
    except Exception:
        return None


def is_real_audio_features(af):
    """Return True if af contains genuine, finite acoustic telemetry rather than fallback/NaN placeholders."""
    if not isinstance(af, dict) or not af:
        return False
    source = af.get("source")
    if source in ("not_found", "fallback", "estimated"):
        return False

    metric_keys = ("bpm", "tempo", "energy", "valence")
    has_metric = False
    for k in metric_keys:
        if k in af and af[k] is not None:
            if not _is_finite_number(af[k]):
                return False
            has_metric = True
    if not has_metric:
        return False

    if not source:
        try:
            matches_poisoned = all(
                _is_finite_number(af.get(k)) and abs(float(af.get(k)) - v) < 1e-6
                for k, v in LEGACY_FALLBACK_AF.items()
                if k in af
            )
            if matches_poisoned and all(k in af for k in LEGACY_FALLBACK_AF):
                return False
        except (TypeError, ValueError):
            return False

    return True


def format_audio_feature_text(af):
    """Format verified audio features into semantic document text for embeddings."""
    if not is_real_audio_features(af):
        return ""
    raw_bpm = af.get("bpm") if _is_finite_number(af.get("bpm")) else af.get("tempo")
    raw_eng = af.get("energy")
    raw_val = af.get("valence")
    bpm = float(raw_bpm) if _is_finite_number(raw_bpm) else 120.0
    eng = float(raw_eng) if _is_finite_number(raw_eng) else 0.5
    val = float(raw_val) if _is_finite_number(raw_val) else 0.5

    e_label = "High Energy" if eng >= 0.7 else ("Low Energy Chill" if eng <= 0.35 else "Medium Energy")
    v_label = "Upbeat Happy" if val >= 0.65 else ("Sad Dark Melancholy" if val <= 0.35 else "Neutral Vibe")

    parts = [f"Tempo: {bpm:.1f} BPM", f"{e_label} ({eng:.2f})", f"{v_label} ({val:.2f})"]

    dance = af.get("danceability")
    if _is_finite_number(dance) and dance >= 0.72:
        parts.append("Danceable")
    acoustic = af.get("acousticness")
    if _is_finite_number(acoustic) and acoustic >= 0.70:
        parts.append("Acoustic")
    instrumental = af.get("instrumentalness")
    if _is_finite_number(instrumental) and instrumental >= 0.50:
        parts.append("Instrumental")
    speech = af.get("speechiness")
    if _is_finite_number(speech) and speech >= 0.33:
        parts.append("Spoken/Rap")

    return " | ".join(parts)


def normalize_avoid_list(items):
    """Normalize a list or comma-separated string into deduplicated clean phrases."""
    if not items:
        return []
    if isinstance(items, str):
        s = items.strip()
        if not s:
            return []
        m = _COMMA_ARTIST_PREFIX_RE.match(s)
        if m and m.group(1).strip().lower() == s.lower():
            raw_items = [s]
        else:
            raw_items = s.split(",")
    else:
        raw_items = list(items)
    cleaned = []
    seen = set()
    for item in raw_items:
        val = str(item or "").strip()
        val_low = val.lower()
        if val and val_low not in seen:
            seen.add(val_low)
            cleaned.append(val)
    return cleaned


def _extract_artist_names_lower(artists_value):
    if not artists_value:
        return set()
    if isinstance(artists_value, str):
        s = artists_value.strip()
        if not s:
            return set()
        out = {s.lower()}
        m = _COMMA_ARTIST_PREFIX_RE.match(s)
        if m:
            lead = m.group(1).strip()
            out.add(lead.lower())
            rest = s[m.end() :].strip()
            for p in rest.split(","):
                if p.strip():
                    out.add(p.strip().lower())
        else:
            for p in s.split(","):
                if p.strip():
                    out.add(p.strip().lower())
        return out
    if isinstance(artists_value, (list, tuple, set)):
        out = set()
        for item in artists_value:
            if isinstance(item, dict):
                name = str(item.get("name") or "").strip().lower()
                if name:
                    out.add(name)
            elif item is not None:
                name = str(item).strip().lower()
                if name:
                    out.add(name)
        return out
    return set()


def matches_avoided_artist(artists_value, avoid_artists):
    """Exact case-insensitive artist match preserving comma-containing artist names."""
    avoid_low = {a.lower() for a in normalize_avoid_list(avoid_artists)}
    if not avoid_low or not artists_value:
        return False
    track_artists = _extract_artist_names_lower(artists_value)
    if avoid_low & track_artists:
        return True
    if isinstance(artists_value, str):
        raw_low = artists_value.strip().lower()
        for av in avoid_low:
            if "," in av and re.search(rf"(?:^|,\s*){re.escape(av)}(?:$|,\s*)", raw_low):
                return True
    return False


def matches_avoided_genre(genres_value, avoid_genres):
    """Word/phrase-boundary genre matching across comma-separated strings or genre lists."""
    avoid_list = normalize_avoid_list(avoid_genres)
    if not avoid_list or not genres_value:
        return False

    if isinstance(genres_value, str):
        track_genres = [g.strip().lower() for g in genres_value.split(",") if g.strip()]
    elif isinstance(genres_value, (list, tuple, set)):
        track_genres = [str(g).strip().lower() for g in genres_value if str(g or "").strip()]
    else:
        return False

    if not track_genres:
        return False

    patterns = [
        re.compile(rf"(?<![A-Za-z0-9]){re.escape(ag.lower())}(?![A-Za-z0-9])", re.IGNORECASE)
        for ag in avoid_list
    ]
    for tg in track_genres:
        for pat in patterns:
            if pat.search(tg):
                return True
    return False


def spotify_key_to_camelot(key, mode):
    """Convert Spotify pitch class (0-11) and mode (0=minor, 1=major) to Camelot (num, letter)."""
    if isinstance(key, bool) or isinstance(mode, bool) or key is None or mode is None:
        return None
    try:
        k = int(key)
        m = int(mode)
    except (TypeError, ValueError):
        return None
    if k < 0 or k > 11 or m not in (0, 1):
        return None
    num = _CAMELOT_MAJOR[k] if m == 1 else _CAMELOT_MINOR[k]
    letter = "B" if m == 1 else "A"
    return (num, letter)


def format_camelot_label(key, mode):
    cam = spotify_key_to_camelot(key, mode)
    return f"{cam[0]}{cam[1]}" if cam else None


def camelot_distance(c1, c2):
    """Compute harmonic wheel distance between two Camelot tuples."""
    if c1 is None or c2 is None:
        return 3
    n1, l1 = c1
    n2, l2 = c2
    wheel_diff = min((n1 - n2) % 12, (n2 - n1) % 12)
    if wheel_diff == 0:
        return 0 if l1 == l2 else 1
    if wheel_diff == 1 and l1 == l2:
        return 1
    return wheel_diff + (1 if l1 != l2 else 0)


def _track_energy(tr):
    val = tr.get("energy")
    return float(val) if _is_finite_number(val) else 0.5


def _track_bpm(tr):
    val = tr.get("bpm")
    return float(val) if _is_finite_number(val) else 120.0


def _track_primary_artist(tr):
    art_src = tr.get("artist_list") or tr.get("artist") or tr.get("artists") or ""
    return _extract_primary_artist(art_src).lower()


def sequence_playlist_tracks(tracks, flow_mode="mmr", seed=None):
    """Re-order playlist tracks using acoustic energy, BPM, or Camelot harmonic transitions."""
    items = [dict(t) for t in (tracks or [])]
    n = len(items)
    if n <= 1 or not flow_mode or flow_mode == "mmr":
        return items

    if flow_mode == "energy_ramp":
        return sorted(items, key=lambda t: (_track_energy(t), _track_bpm(t)))

    if flow_mode == "chill_descent":
        return sorted(items, key=lambda t: (_track_energy(t), _track_bpm(t)), reverse=True)

    if flow_mode == "warmup_peak_cooldown":
        def intensity(t):
            norm_bpm = min(1.0, max(0.0, (_track_bpm(t) - 60.0) / 120.0))
            return 0.65 * _track_energy(t) + 0.35 * norm_bpm

        ranked = sorted(items, key=intensity)
        if n < 3:
            return ranked
        n_warm = max(1, round(n * 0.30))
        n_cool = max(1, round(n * 0.30))
        n_peak = max(1, n - n_warm - n_cool)
        lower_pool = ranked[: n - n_peak]
        peak_pool = ranked[n - n_peak :]

        warmup = lower_pool[0::2]
        cooldown = list(reversed(lower_pool[1::2]))
        peak_left = peak_pool[0::2]
        peak_right = list(reversed(peak_pool[1::2]))
        return warmup + peak_left + peak_right + cooldown

    if flow_mode == "harmonic":
        remaining = list(items)
        ordered = [remaining.pop(0)]
        while remaining:
            cur = ordered[-1]
            c_cur = spotify_key_to_camelot(cur.get("key"), cur.get("mode"))
            b_cur = _track_bpm(cur)
            e_cur = _track_energy(cur)
            pa_cur = _track_primary_artist(cur)

            def cost(cand):
                c_cand = spotify_key_to_camelot(cand.get("key"), cand.get("mode"))
                same_art = 25.0 if _track_primary_artist(cand) == pa_cur else 0.0
                return (
                    camelot_distance(c_cur, c_cand) * 15.0
                    + abs(b_cur - _track_bpm(cand)) * 0.5
                    + abs(e_cur - _track_energy(cand)) * 20.0
                    + same_art
                )

            best_idx = min(range(len(remaining)), key=lambda idx: cost(remaining[idx]))
            ordered.append(remaining.pop(best_idx))
        return ordered

    if flow_mode == "shuffle":
        rng = random.Random(seed)
        pool = list(items)
        rng.shuffle(pool)
        ordered = []
        while pool:
            prev_art = _track_primary_artist(ordered[-1]) if ordered else None
            pick_idx = 0
            if prev_art is not None:
                for idx, cand in enumerate(pool):
                    if _track_primary_artist(cand) != prev_art:
                        pick_idx = idx
                        break
            ordered.append(pool.pop(pick_idx))
        return ordered

    return items


def _slugify_playlist_id(name):
    slug = re.sub(r"[^A-Za-z0-9]+", "-", str(name or "playlist")).strip("-").lower()
    return slug[:40] or "playlist"


def save_playlist_to_archive(playlist_payload, archive_dir=None):
    """Save a generated playlist into playlist_history/ with a unique ID and return its ID."""
    target_dir = archive_dir or getattr(
        config, "PLAYLIST_HISTORY_DIR", os.path.join(config.BASE_DIR, "03_Agentic_Engine", "playlist_history")
    )
    os.makedirs(target_dir, exist_ok=True)
    ts_part = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    slug = _slugify_playlist_id(playlist_payload.get("playlist_name"))
    candidate_id = f"{ts_part}_{slug}"
    suffix = 2
    while os.path.exists(os.path.join(target_dir, f"{candidate_id}.json")):
        candidate_id = f"{ts_part}_{slug}_{suffix}"
        suffix += 1

    payload = dict(playlist_payload)
    payload["id"] = candidate_id
    atomic_write_json(os.path.join(target_dir, f"{candidate_id}.json"), payload, indent=2)
    return candidate_id


def _summarize_playlist_entry(pid, data):
    tracks = data.get("tracks") or []
    bpms = [float(t["bpm"]) for t in tracks if _is_finite_number(t.get("bpm"))]
    local_count = sum(1 for t in tracks if t.get("source") == "Local Library")
    return {
        "id": pid,
        "playlist_name": data.get("playlist_name", "AI Playlist"),
        "playlist_description": data.get("playlist_description", ""),
        "prompt": data.get("prompt", ""),
        "generated_at": data.get("generated_at", ""),
        "track_count": len(tracks),
        "avg_bpm": round(sum(bpms) / len(bpms), 1) if bpms else None,
        "local_count": local_count,
        "new_count": len(tracks) - local_count,
        "flow_mode": data.get("flow_mode", "mmr"),
    }


def list_archived_playlists(archive_dir=None):
    """Return metadata summaries for archived playlists, sorted newest first."""
    target_dir = archive_dir or getattr(
        config, "PLAYLIST_HISTORY_DIR", os.path.join(config.BASE_DIR, "03_Agentic_Engine", "playlist_history")
    )
    if not os.path.isdir(target_dir):
        return []
    summaries = []
    for fn in os.listdir(target_dir):
        if not fn.endswith(".json"):
            continue
        pid = fn[:-5]
        if not _ARCHIVE_ID_RE.match(pid):
            continue
        data = load_json_safe(os.path.join(target_dir, fn))
        if isinstance(data, dict):
            summaries.append(_summarize_playlist_entry(pid, data))
    summaries.sort(key=lambda item: (item.get("generated_at") or "", item["id"]), reverse=True)
    return summaries


def load_archived_playlist(playlist_id, archive_dir=None):
    """Load an archived playlist safely after validating its ID."""
    if not isinstance(playlist_id, str) or not _ARCHIVE_ID_RE.match(playlist_id):
        return None
    target_dir = archive_dir or getattr(
        config, "PLAYLIST_HISTORY_DIR", os.path.join(config.BASE_DIR, "03_Agentic_Engine", "playlist_history")
    )
    path = os.path.join(target_dir, f"{playlist_id}.json")
    data = load_json_safe(path)
    return data if isinstance(data, dict) else None


def delete_archived_playlist(playlist_id, archive_dir=None):
    """Delete an archived playlist safely after validating its ID."""
    if not isinstance(playlist_id, str) or not _ARCHIVE_ID_RE.match(playlist_id):
        return False
    target_dir = archive_dir or getattr(
        config, "PLAYLIST_HISTORY_DIR", os.path.join(config.BASE_DIR, "03_Agentic_Engine", "playlist_history")
    )
    path = os.path.join(target_dir, f"{playlist_id}.json")
    if os.path.exists(path):
        os.remove(path)
        return True
    return False


def _sanitize_csv_cell(val):
    """Neutralize spreadsheet formula injection (=, +, -, @, tab, CR) on text cells."""
    if val is None or isinstance(val, (int, float)):
        return val
    s = str(val)
    if s and s[0] in _CSV_FORMULA_PREFIXES:
        return "'" + s
    return s


def _resolve_track_export_url(t):
    """Resolve the best Spotify or YouTube Music URL for exporting a track row."""
    if not isinstance(t, dict):
        return ""
    sp_url = str(t.get("spotify_url") or "").strip()
    if sp_url.startswith("https://") or sp_url.startswith("http://"):
        return sp_url
    yt_url = str(t.get("youtube_url") or "").strip()
    if yt_url.startswith("https://") or yt_url.startswith("http://"):
        return yt_url

    sp_id = t.get("spotify_id") if is_valid_spotify_id(t.get("spotify_id")) else None
    if sp_id:
        return f"https://open.spotify.com/track/{sp_id}"

    tid = str(t.get("id") or "").strip()
    vid = extract_ytm_video_id(t.get("video_id") or tid)
    if vid:
        return f"https://music.youtube.com/watch?v={vid}"
    if is_valid_spotify_id(tid):
        return f"https://open.spotify.com/track/{tid}"
    return f"https://open.spotify.com/track/{tid}" if tid else ""


def format_playlist_csv(playlist_data):
    """Serialize a playlist payload into CSV text with formula-injection neutralization."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["#", "Name", "Artist", "Source", "BPM", "Energy", "Valence", "Key", "Track URL", "Track ID"])
    for idx, t in enumerate(playlist_data.get("tracks") or [], start=1):
        tid = t.get("id", "")
        cam = format_camelot_label(t.get("key"), t.get("mode")) or ""
        url = _resolve_track_export_url(t)
        writer.writerow(
            [
                idx,
                _sanitize_csv_cell(t.get("name", "")),
                _sanitize_csv_cell(t.get("artist", "")),
                _sanitize_csv_cell(t.get("source", "")),
                t.get("bpm", ""),
                t.get("energy", ""),
                t.get("valence", ""),
                cam,
                _sanitize_csv_cell(url),
                _sanitize_csv_cell(tid),
            ]
        )
    return buf.getvalue()


def format_playlist_m3u(playlist_data):
    """Serialize a playlist payload into Extended M3U format."""
    name = str(playlist_data.get("playlist_name") or "AI Playlist").replace("\n", " ")
    lines = ["#EXTM3U", f"#PLAYLIST:{name}"]
    for t in playlist_data.get("tracks") or []:
        artist = str(t.get("artist") or "Unknown").replace("\n", " ")
        title = str(t.get("name") or "Unknown").replace("\n", " ")
        url = _resolve_track_export_url(t)
        lines.append(f"#EXTINF:-1,{artist} - {title}")
        if url:
            lines.append(url)
    return "\n".join(lines) + "\n"


def format_playlist_markdown(playlist_data):
    """Serialize a playlist payload into Markdown."""
    name = playlist_data.get("playlist_name") or "AI Playlist"
    desc = playlist_data.get("playlist_description") or ""
    prompt = playlist_data.get("prompt") or ""
    tracks = playlist_data.get("tracks") or []
    lines = [f"# {name}", ""]
    if prompt:
        lines.append(f"**Prompt:** {prompt}  ")
    if desc:
        lines.append(f"**Vibe:** {desc}  ")
    lines.append(f"**Total Tracks:** {len(tracks)}")
    lines.extend(["", "| # | Track | Artist | Source | BPM | Energy | Valence | Key | Link |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
    for idx, t in enumerate(tracks, start=1):
        url = _resolve_track_export_url(t)
        link_lbl = "YT Music" if "music.youtube.com" in url else "Spotify"
        link = f"[{link_lbl}]({url})" if url else ""
        cam = format_camelot_label(t.get("key"), t.get("mode")) or "-"
        t_name = str(t.get("name") or "").replace("|", "\\|")
        t_art = str(t.get("artist") or "").replace("|", "\\|")
        lines.append(
            f"| {idx} | {t_name} | {t_art} | {t.get('source', '')} | "
            f"{t.get('bpm', '-')} | {t.get('energy', '-')} | {t.get('valence', '-')} | {cam} | {link} |"
        )
    return "\n".join(lines) + "\n"


def is_valid_ytm_video_id(vid):
    """Return True if vid is an 11-character YouTube/YTM videoId."""
    return isinstance(vid, str) and bool(_YTM_VIDEO_ID_RE.match(vid))


def is_valid_ytm_id(tid):
    """Return True if tid is a prefixed 'yt:<11-char videoId>' track ID."""
    return isinstance(tid, str) and bool(_YTM_TYPED_ID_RE.match(tid))


def extract_ytm_video_id(val):
    """Extract an 11-char videoId from yt:<id>, URL, or bare videoId."""
    raw = str(val or "").strip()
    if not raw:
        return None
    m = _YTM_TYPED_ID_RE.match(raw)
    if m:
        return m.group(1)
    if _YTM_VIDEO_ID_RE.match(raw):
        return raw
    for pat in (_YTM_URL_RE, _YOUTU_BE_RE):
        um = pat.search(raw)
        if um:
            return um.group(1)
    return None


def get_track_provider(track_or_id):
    """Determine track provider: 'spotify', 'ytmusic', or 'both'."""
    if isinstance(track_or_id, dict):
        prov = str(track_or_id.get("provider") or "").strip().lower()
        if prov in ("spotify", "ytmusic", "both"):
            return prov
        has_sp = is_valid_spotify_id(track_or_id.get("spotify_id")) or is_valid_spotify_id(track_or_id.get("id"))
        has_yt = is_valid_ytm_video_id(track_or_id.get("video_id")) or is_valid_ytm_id(track_or_id.get("id"))
        if has_sp and has_yt:
            return "both"
        if has_yt:
            return "ytmusic"
        return "spotify"
    s = str(track_or_id or "").strip()
    if is_valid_ytm_id(s):
        return "ytmusic"
    return "spotify"


def _tag_profile_items(items, prov, is_playlist_wrap=False):
    out = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        cp = dict(item)
        if is_playlist_wrap:
            cp.setdefault("provider", prov)
            cp["tracks"] = _tag_profile_items(cp.get("tracks"), prov, is_playlist_wrap=False)
        else:
            cp.setdefault("provider", prov)
        out.append(cp)
    return out


def load_merged_music_profile(stage1_dir=None, provider=None):
    """
    Load Spotify profile, YouTube Music profile, or a Unified merged profile dict
    combining both platforms according to active_provider preference.
    """
    from core.preferences import get_effective_preferences

    s1_dir = stage1_dir or os.path.join(config.BASE_DIR, "01_Data_Extractor")
    eff_provider = (
        str(provider or get_effective_preferences().get("active_provider", "spotify")).strip().lower()
    )
    if eff_provider not in ("spotify", "ytmusic", "unified"):
        eff_provider = "spotify"

    sp_path = os.path.join(s1_dir, "user_music_profile.json")
    ytm_path = os.path.join(s1_dir, "ytmusic_profile.json")

    sp_prof = load_json_safe(sp_path) if eff_provider in ("spotify", "unified") else None
    ytm_prof = load_json_safe(ytm_path) if eff_provider in ("ytmusic", "unified") else None
    sp_ok = isinstance(sp_prof, dict)
    ytm_ok = isinstance(ytm_prof, dict)

    if eff_provider == "spotify":
        return sp_prof if sp_ok else None
    if eff_provider == "ytmusic":
        return ytm_prof if ytm_ok else None

    if not sp_ok and not ytm_ok:
        return None
    if sp_ok and not ytm_ok:
        return sp_prof
    if ytm_ok and not sp_ok:
        return ytm_prof

    merged = {
        "schema_version": "1.2-unified",
        "generated_at": max(
            str(sp_prof.get("generated_at") or ""),
            str(ytm_prof.get("generated_at") or ""),
        ),
        "providers": ["spotify", "ytmusic"],
        "user_info": sp_prof.get("user_info") or ytm_prof.get("user_info") or {},
        "artists": {
            tr: _tag_profile_items((sp_prof.get("artists") or {}).get(tr), "spotify")
            + _tag_profile_items((ytm_prof.get("artists") or {}).get(tr), "ytmusic")
            for tr in ("short_term", "medium_term", "long_term")
        },
        "tracks": {
            tr: _tag_profile_items((sp_prof.get("tracks") or {}).get(tr), "spotify")
            + _tag_profile_items((ytm_prof.get("tracks") or {}).get(tr), "ytmusic")
            for tr in ("short_term", "medium_term", "long_term")
        },
        "recently_played": [
            {**entry, "track": {**entry["track"], "provider": "spotify"}}
            for entry in (sp_prof.get("recently_played") or [])
            if isinstance(entry, dict) and isinstance(entry.get("track"), dict)
        ]
        + [
            {**entry, "track": {**entry["track"], "provider": "ytmusic"}}
            for entry in (ytm_prof.get("recently_played") or [])
            if isinstance(entry, dict) and isinstance(entry.get("track"), dict)
        ],
        "short_term_artists_top_tracks": _tag_profile_items(
            sp_prof.get("short_term_artists_top_tracks"), "spotify"
        )
        + _tag_profile_items(ytm_prof.get("short_term_artists_top_tracks"), "ytmusic"),
        "liked_songs_sample": _tag_profile_items(sp_prof.get("liked_songs_sample"), "spotify")
        + _tag_profile_items(ytm_prof.get("liked_songs_sample"), "ytmusic"),
        "followed_artists": _tag_profile_items(sp_prof.get("followed_artists"), "spotify")
        + _tag_profile_items(ytm_prof.get("followed_artists"), "ytmusic"),
        "saved_albums": _tag_profile_items(sp_prof.get("saved_albums"), "spotify", is_playlist_wrap=True)
        + _tag_profile_items(ytm_prof.get("saved_albums"), "ytmusic", is_playlist_wrap=True),
        "playlists": _tag_profile_items(sp_prof.get("playlists"), "spotify", is_playlist_wrap=True)
        + _tag_profile_items(ytm_prof.get("playlists"), "ytmusic", is_playlist_wrap=True),
        "audio_features": {
            **(ytm_prof.get("audio_features") or {}),
            **(sp_prof.get("audio_features") or {}),
        },
        "extended_history_summary": sp_prof.get("extended_history_summary")
        or ytm_prof.get("extended_history_summary"),
    }
    return merged
