"""Spotify Web API 2026-compliant playlist, library, playback, and Release Radar helpers."""

import re
from datetime import datetime, timezone

from core.playlist_utils import is_valid_spotify_id

_SPOTIFY_TYPED_URI_RE = re.compile(
    r"^spotify:(track|album|episode|show|audiobook|user|playlist):([A-Za-z0-9]{10,40})$"
)


def sanitize_playlist_meta(name, description=""):
    """Normalize playlist title and description for Spotify API limits."""
    clean_name = re.sub(r"[\r\n\t]+", " ", str(name or "")).strip()
    clean_name = re.sub(r"\s+", " ", clean_name)[:100] or "AI Playlist"

    clean_desc = re.sub(r"[\r\n\t]+", " ", str(description or "")).strip()
    clean_desc = re.sub(r"\s+", " ", clean_desc)[:300]
    return clean_name, clean_desc


def _status_in(exc, codes):
    status = getattr(exc, "http_status", None)
    if status in codes:
        return True
    msg = str(exc)
    return any(str(c) in msg for c in codes)


def create_spotify_playlist(sp, name, description="", public=False, collaborative=False):
    """Create a Spotify playlist using 2026 /me/playlists endpoint with legacy fallback."""
    clean_name, clean_desc = sanitize_playlist_meta(name, description)
    payload = {
        "name": clean_name,
        "public": bool(public),
        "collaborative": bool(collaborative),
        "description": clean_desc,
    }
    try:
        if hasattr(sp, "current_user_playlist_create"):
            return sp.current_user_playlist_create(
                name=clean_name,
                public=bool(public),
                collaborative=bool(collaborative),
                description=clean_desc,
            )
        return sp._post("me/playlists", payload=payload)
    except Exception as exc:
        if _status_in(exc, (403, 404, 405)):
            user_id = sp.current_user()["id"]
            return sp.user_playlist_create(
                user=user_id,
                name=clean_name,
                public=bool(public),
                collaborative=bool(collaborative),
                description=clean_desc,
            )
        raise


def add_items_to_spotify_playlist(sp, playlist_id, track_uris, batch_size=100):
    """Add track URIs to a playlist in chunks using Spotify 2026 POST /playlists/{id}/items first."""
    uris = [u for u in track_uris if u]
    if not uris:
        return
    step = max(1, min(100, int(batch_size)))
    for i in range(0, len(uris), step):
        batch = uris[i : i + step]
        try:
            sp._post(f"playlists/{playlist_id}/items", payload={"uris": batch})
        except Exception as exc:
            if _status_in(exc, (400, 403, 404, 405)) or isinstance(exc, AttributeError):
                if hasattr(sp, "playlist_add_items"):
                    sp.playlist_add_items(playlist_id, batch)
                else:
                    raise
            else:
                raise


def fetch_playlist_raw_entries_2026(sp, playlist_id, limit=50):
    """
    Fetch raw playlist entries via Spotify 2026 GET /playlists/{id}/items preserving
    0-based positions, added_at, local tracks, and podcast episodes alongside snapshot_id.
    """
    entries = []
    snapshot_id = None
    eff_limit = max(1, min(50, int(limit or 50)))
    resp = sp._get(f"playlists/{playlist_id}/items", limit=eff_limit)
    while resp:
        if snapshot_id is None and isinstance(resp, dict) and resp.get("snapshot_id"):
            snapshot_id = resp.get("snapshot_id")
        for entry in (resp.get("items") or []):
            if not isinstance(entry, dict):
                continue
            entries.append(entry)
        if resp.get("next"):
            resp = sp.next(resp)
        else:
            break
    return entries, snapshot_id


def fetch_playlist_items_2026(sp, playlist_id, limit=50):
    """Fetch playlist track objects via Spotify 2026 /playlists/{id}/items endpoint (max limit 50)."""
    entries, _ = fetch_playlist_raw_entries_2026(sp, playlist_id, limit=limit)
    tracks = []
    for entry in entries:
        track_obj = entry.get("track") or entry.get("item") or (entry if "name" in entry else None)
        if not isinstance(track_obj, dict):
            continue
        if track_obj.get("is_local") or track_obj.get("type") == "episode":
            continue
        if not track_obj.get("id") or not track_obj.get("name"):
            continue
        added_at = entry.get("added_at")
        if added_at and "added_at" not in track_obj:
            track_obj = {**track_obj, "added_at": added_at}
        tracks.append(track_obj)
    return tracks


def remove_spotify_playlist_positions(sp, playlist_id, uri_positions, snapshot_id=None):
    """
    Remove specific track occurrences by (uri, 0-based position) via DELETE /playlists/{id}/items
    without touching other tracks, local files, or podcast episodes.
    """
    grouped = {}
    for uri, pos in uri_positions or []:
        if not uri or not isinstance(pos, int) or isinstance(pos, bool) or pos < 0:
            continue
        grouped.setdefault(str(uri), []).append(int(pos))
    if not grouped:
        return 0

    items_spec = [{"uri": uri, "positions": sorted(set(positions))} for uri, positions in grouped.items()]
    removed = sum(len(x["positions"]) for x in items_spec)

    for i in range(0, len(items_spec), 100):
        chunk = items_spec[i : i + 100]
        payload = {"tracks": chunk}
        if snapshot_id:
            payload["snapshot_id"] = snapshot_id
        try:
            res = sp._delete(f"playlists/{playlist_id}/items", payload=payload)
            if isinstance(res, dict) and res.get("snapshot_id"):
                snapshot_id = res["snapshot_id"]
        except Exception as exc:
            if _status_in(exc, (400, 403, 404, 405)) or isinstance(exc, AttributeError):
                if hasattr(sp, "playlist_remove_specific_occurrences_of_items"):
                    res = sp.playlist_remove_specific_occurrences_of_items(
                        playlist_id, chunk, snapshot_id=snapshot_id
                    )
                    if isinstance(res, dict) and res.get("snapshot_id"):
                        snapshot_id = res["snapshot_id"]
                else:
                    raise
            else:
                raise
    return removed


def enrich_artist_genres_2026(sp, artist_ids, existing_map=None, max_lookups=25, max_empty_streak=5):
    """
    Safely look up artist genres one-by-one using GET /artists/{id} (2026 compliant;
    batch GET /artists?ids=... was removed in Feb 2026). Aborts early if Dev Mode
    returns empty/missing genres or restricts the endpoint.
    """
    existing = existing_map if isinstance(existing_map, dict) else {}
    out = {}
    targets = []
    seen = set()
    for raw_aid in artist_ids or []:
        aid = str(raw_aid or "").strip()
        if not aid or aid in seen or aid in existing or not is_valid_spotify_id(aid):
            continue
        seen.add(aid)
        targets.append(aid)
        if len(targets) >= max(1, int(max_lookups)):
            break

    empty_streak = 0
    for aid in targets:
        try:
            art = sp.artist(aid)
            if not isinstance(art, dict):
                empty_streak += 1
            else:
                genres = list(art.get("genres") or [])
                out[aid] = genres
                empty_streak = 0 if genres else empty_streak + 1
            if empty_streak >= max(1, int(max_empty_streak)):
                break
        except Exception:
            break
    return out


def get_currently_playing_track(sp):
    """Fetch the user's currently playing Spotify track safely."""
    resp = None
    try:
        if hasattr(sp, "current_user_playing_track"):
            resp = sp.current_user_playing_track()
        elif hasattr(sp, "currently_playing"):
            resp = sp.currently_playing()
        else:
            resp = sp._get("me/player/currently-playing")
    except Exception as exc:
        msg = str(exc)
        if "404" in msg or "204" in msg:
            return None
        raise

    if not isinstance(resp, dict):
        return None
    item = resp.get("item")
    if not isinstance(item, dict) or item.get("type") == "episode" or item.get("is_local"):
        return None

    tid = item.get("id")
    name = item.get("name")
    if not tid or not name:
        return None

    artists = [a.get("name") for a in (item.get("artists") or []) if isinstance(a, dict) and a.get("name")]
    album = item.get("album") or {}
    images = album.get("images") or []
    return {
        "id": str(tid),
        "name": name,
        "artist": ", ".join(artists) if artists else "Unknown",
        "artist_list": artists,
        "album": album.get("name", ""),
        "image": images[0].get("url") if images and isinstance(images[0], dict) else None,
        "explicit": bool(item.get("explicit")),
        "is_playing": bool(resp.get("is_playing", False)),
        "progress_ms": resp.get("progress_ms", 0),
        "duration_ms": item.get("duration_ms", 0),
        "spotify_url": f"https://open.spotify.com/track/{tid}",
    }


def list_user_owned_playlists(sp, limit=50):
    """List personal playlists owned by the authenticated user."""
    user = sp.current_user()
    uid = user.get("id")
    owned = []
    resp = sp.current_user_playlists(limit=min(50, int(limit)))
    while resp:
        for pl in resp.get("items") or []:
            if not isinstance(pl, dict):
                continue
            if (pl.get("owner") or {}).get("id") == uid and pl.get("id"):
                items_meta = pl.get("items") or pl.get("tracks") or {}
                owned.append(
                    {
                        "id": pl["id"],
                        "name": pl.get("name", "Untitled"),
                        "tracks_total": items_meta.get("total", 0) if isinstance(items_meta, dict) else 0,
                        "public": bool(pl.get("public", False)),
                        "url": (pl.get("external_urls") or {}).get("spotify", f"https://open.spotify.com/playlist/{pl['id']}"),
                    }
                )
        if resp.get("next") and len(owned) < 200:
            resp = sp.next(resp)
        else:
            break
    return owned


def replace_spotify_playlist_items(sp, playlist_id, track_uris, name=None, description=None):
    """Replace all items in an existing Spotify playlist via 2026 /items endpoint."""
    uris = [u for u in track_uris if u]
    first_chunk = uris[:100]
    rest = uris[100:]

    if name is not None or description is not None:
        clean_name, clean_desc = sanitize_playlist_meta(name or "AI Playlist", description or "")
        try:
            if hasattr(sp, "playlist_change_details"):
                sp.playlist_change_details(playlist_id, name=clean_name, description=clean_desc)
            else:
                sp._put(f"playlists/{playlist_id}", payload={"name": clean_name, "description": clean_desc})
        except Exception:
            pass

    try:
        sp._put(f"playlists/{playlist_id}/items", payload={"uris": first_chunk})
    except Exception as exc:
        if _status_in(exc, (403, 404, 405)) or isinstance(exc, AttributeError):
            if hasattr(sp, "playlist_replace_items"):
                sp.playlist_replace_items(playlist_id, first_chunk)
            else:
                sp.user_playlist_replace_tracks(sp.current_user()["id"], playlist_id, first_chunk)
        else:
            raise

    if rest:
        add_items_to_spotify_playlist(sp, playlist_id, rest, batch_size=100)


def _normalize_spotify_uri(uri_or_id, default_type="track"):
    """Normalize a 22-char base62 ID, Spotify URL, or URI into a canonical spotify:<type>:<id> URI."""
    raw = str(uri_or_id or "").strip()
    if not raw:
        return None
    if _SPOTIFY_TYPED_URI_RE.match(raw):
        return raw
    m = re.search(
        r"open\.spotify\.com/(track|album|episode|show|playlist)/([A-Za-z0-9]{10,40})",
        raw,
    )
    if m:
        return f"spotify:{m.group(1)}:{m.group(2)}"
    if is_valid_spotify_id(raw):
        return f"spotify:{default_type}:{raw}"
    return None


def _mutate_spotify_library(sp, uris, remove=False):
    clean_uris = []
    seen = set()
    for item in uris or []:
        norm = _normalize_spotify_uri(item, default_type="track")
        if norm and norm not in seen:
            seen.add(norm)
            clean_uris.append(norm)
    if not clean_uris:
        return {"count": 0, "uris": []}

    for i in range(0, len(clean_uris), 40):
        chunk = clean_uris[i : i + 40]
        uris_param = ",".join(chunk)
        try:
            if remove:
                sp._delete("me/library", uris=uris_param)
            else:
                sp._put("me/library", uris=uris_param)
        except Exception as exc:
            if _status_in(exc, (403, 404, 405)):
                track_ids = [u.split(":")[-1] for u in chunk if u.startswith("spotify:track:")]
                if track_ids:
                    if remove and hasattr(sp, "current_user_saved_tracks_delete"):
                        sp.current_user_saved_tracks_delete(track_ids)
                    elif not remove and hasattr(sp, "current_user_saved_tracks_add"):
                        sp.current_user_saved_tracks_add(track_ids)
                    else:
                        raise
                else:
                    raise
            else:
                raise
    return {"count": len(clean_uris), "uris": clean_uris}


def save_to_spotify_library(sp, uris):
    """Save up to 40 Spotify URIs per request using Feb 2026 PUT /me/library?uris=..."""
    return _mutate_spotify_library(sp, uris, remove=False)


def remove_from_spotify_library(sp, uris):
    """Remove up to 40 Spotify URIs per request using Feb 2026 DELETE /me/library?uris=..."""
    return _mutate_spotify_library(sp, uris, remove=True)


def _format_playback_item(item):
    if not isinstance(item, dict) or item.get("type") == "episode" or item.get("is_local"):
        return None
    tid = item.get("id")
    name = item.get("name")
    if not tid or not name:
        return None
    artists = [a.get("name") for a in (item.get("artists") or []) if isinstance(a, dict) and a.get("name")]
    album = item.get("album") or {}
    return {
        "id": str(tid),
        "name": name,
        "artist": ", ".join(artists) if artists else "Unknown",
        "artist_list": artists,
        "album": album.get("name", ""),
        "spotify_url": f"https://open.spotify.com/track/{tid}",
    }


def get_user_playback_queue(sp):
    """Fetch currently playing track + upcoming queue via GET /me/player/queue."""
    resp = sp.queue() if hasattr(sp, "queue") else sp._get("me/player/queue")
    if not isinstance(resp, dict):
        return {"currently_playing": None, "queue": []}
    cur = _format_playback_item(resp.get("currently_playing"))
    q_items = []
    for raw in resp.get("queue") or []:
        formatted = _format_playback_item(raw)
        if formatted:
            q_items.append(formatted)
    return {"currently_playing": cur, "queue": q_items}


def queue_tracks_on_spotify(sp, track_uris, max_items=30):
    """Append tracks to the active Spotify playback queue via POST /me/player/queue."""
    cap = max(1, min(50, int(max_items or 30)))
    clean_uris = []
    seen = set()
    for item in track_uris or []:
        norm = _normalize_spotify_uri(item, default_type="track")
        if norm and norm.startswith("spotify:track:") and norm not in seen:
            seen.add(norm)
            clean_uris.append(norm)
            if len(clean_uris) >= cap:
                break

    queued = 0
    errors = []
    for uri in clean_uris:
        try:
            sp.add_to_queue(uri)
            queued += 1
        except Exception as exc:
            errors.append(str(exc))
            if "404" in str(exc) or "NO_ACTIVE_DEVICE" in str(exc) or "403" in str(exc):
                break
    return {"queued": queued, "requested": len(clean_uris), "errors": errors}


def start_spotify_playback(sp, track_uris, device_id=None):
    """Start immediate playback of a track URI list via PUT /me/player/play."""
    clean_uris = []
    seen = set()
    for item in track_uris or []:
        norm = _normalize_spotify_uri(item, default_type="track")
        if norm and norm.startswith("spotify:track:") and norm not in seen:
            seen.add(norm)
            clean_uris.append(norm)
            if len(clean_uris) >= 100:
                break
    if not clean_uris:
        raise ValueError("No valid Spotify track URIs to play.")
    sp.start_playback(uris=clean_uris, device_id=device_id)
    return {"started": True, "count": len(clean_uris)}


def _parse_release_date(val):
    s = str(val or "").strip()
    if not s:
        return None
    try:
        if len(s) >= 10:
            dt = datetime.strptime(s[:10], "%Y-%m-%d")
        elif len(s) == 7:
            dt = datetime.strptime(s, "%Y-%m")
        elif len(s) == 4 and s.isdigit():
            dt = datetime.strptime(s, "%Y")
        else:
            return None
        return dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def fetch_personal_release_radar(sp, artist_ids, days=45, max_artists=25, now=None):
    """
    Build a Personal Release Radar from recent albums & singles of the user's Top/Followed
    artists using GET /artists/{id}/albums and GET /albums/{id}/tracks (2026 compliant).
    """
    now_dt = now or datetime.now(timezone.utc)
    cutoff_sec = max(1, int(days or 45)) * 86400.0
    cap_artists = max(1, min(50, int(max_artists or 25)))

    targets = []
    seen_aids = set()
    for raw_aid in artist_ids or []:
        aid = str(raw_aid or "").strip()
        if aid and aid not in seen_aids and is_valid_spotify_id(aid):
            seen_aids.add(aid)
            targets.append(aid)
            if len(targets) >= cap_artists:
                break

    albums_by_id = {}
    for aid in targets:
        try:
            resp = sp.artist_albums(aid, include_groups="album,single", limit=10)
        except Exception:
            continue
        for alb in (resp or {}).get("items") or []:
            if not isinstance(alb, dict) or not alb.get("id"):
                continue
            r_date_str = str(alb.get("release_date") or "")
            r_dt = _parse_release_date(r_date_str)
            if r_dt is None:
                continue
            age_sec = (now_dt - r_dt).total_seconds()
            if age_sec < -86400.0 or age_sec > cutoff_sec:
                continue
            alb_id = str(alb["id"])
            if alb_id not in albums_by_id:
                images = alb.get("images") or []
                albums_by_id[alb_id] = {
                    "id": alb_id,
                    "name": alb.get("name") or "Untitled Release",
                    "album_type": alb.get("album_type") or "single",
                    "release_date": r_date_str,
                    "image": images[0].get("url") if images and isinstance(images[0], dict) else None,
                    "artists": [
                        a.get("name")
                        for a in (alb.get("artists") or [])
                        if isinstance(a, dict) and a.get("name")
                    ],
                }

    sorted_albums = sorted(albums_by_id.values(), key=lambda a: a["release_date"], reverse=True)
    tracks = []
    seen_tids = set()
    for alb in sorted_albums[:40]:
        try:
            tr_resp = sp.album_tracks(alb["id"], limit=50)
        except Exception:
            continue
        for raw_t in ((tr_resp or {}).get("items") or [])[:10]:
            if not isinstance(raw_t, dict) or not raw_t.get("id") or not raw_t.get("name"):
                continue
            if raw_t.get("is_local") or raw_t.get("type") == "episode":
                continue
            tid = str(raw_t["id"])
            if tid in seen_tids:
                continue
            seen_tids.add(tid)
            artists = [
                a.get("name")
                for a in (raw_t.get("artists") or [])
                if isinstance(a, dict) and a.get("name")
            ] or alb["artists"]
            tracks.append(
                {
                    "id": tid,
                    "name": raw_t["name"],
                    "artist": ", ".join(artists) if artists else "Unknown",
                    "artist_list": artists,
                    "album": alb["name"],
                    "album_type": alb["album_type"],
                    "release_date": alb["release_date"],
                    "image": alb["image"],
                    "explicit": bool(raw_t.get("explicit", False)),
                    "source": "Release Radar",
                    "spotify_url": f"https://open.spotify.com/track/{tid}",
                }
            )

    return {"releases": sorted_albums, "tracks": tracks}
