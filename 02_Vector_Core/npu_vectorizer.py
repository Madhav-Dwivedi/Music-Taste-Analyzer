import argparse
import hashlib
import json
import os
import re
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config
from core.io_utils import (
    atomic_output_file,
    atomic_write_json,
    configure_utf8_stdio,
    get_openvino_devices,
    load_json_safe,
)
from core.playlist_utils import (
    _extract_primary_artist,
    extract_ytm_video_id,
    format_audio_feature_text,
    get_track_fingerprint,
    get_track_provider,
    is_real_audio_features,
    is_valid_spotify_id,
    load_merged_music_profile,
)
from core.preferences import _sanitize_llm_url, get_effective_preferences

MODEL_ID = config.EMBED_MODEL_ID
EMBED_MODEL_DIR = getattr(config, "EMBED_MODEL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "embed_ov_model"))


def mean_pooling(model_output, attention_mask):
    """Mean Pooling - Take attention mask into account for correct averaging."""
    import torch

    token_embeddings = model_output[0] if not hasattr(model_output, "last_hidden_state") else model_output.last_hidden_state
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


def _has_cached_openvino_ir(model_dir, expected_model_id=None):
    if not (
        os.path.isdir(model_dir)
        and os.path.exists(os.path.join(model_dir, "openvino_model.xml"))
        and os.path.exists(os.path.join(model_dir, "openvino_model.bin"))
    ):
        return False
    marker_path = os.path.join(model_dir, ".model_id")
    target_id = str(expected_model_id or MODEL_ID).strip()
    if os.path.exists(marker_path):
        try:
            with open(marker_path, "r", encoding="utf-8") as mf:
                return mf.read().strip() == target_id
        except OSError:
            return False
    # Legacy cache without marker: only trust if MODEL_ID matches the original default
    return target_id == "sentence-transformers/all-MiniLM-L6-v2"


def get_openvino_model():
    from transformers import AutoTokenizer

    print(f"[1/4] Loading {MODEL_ID} optimized for OpenVINO...")
    dev_info = get_openvino_devices()

    tokenizer_src = EMBED_MODEL_DIR if os.path.exists(os.path.join(EMBED_MODEL_DIR, "tokenizer_config.json")) else MODEL_ID
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src)

    model = None
    try:
        from optimum.intel import OVModelForFeatureExtraction

        if not _has_cached_openvino_ir(EMBED_MODEL_DIR, MODEL_ID):
            print(f"      * Exporting & caching OpenVINO IR to {EMBED_MODEL_DIR}...")
            os.makedirs(EMBED_MODEL_DIR, exist_ok=True)
            exported_model = OVModelForFeatureExtraction.from_pretrained(MODEL_ID, export=True, compile=False)
            # Save BEFORE any NPU static reshape so the cached IR stays dynamic for GPU/CPU.
            exported_model.save_pretrained(EMBED_MODEL_DIR)
            tokenizer.save_pretrained(EMBED_MODEL_DIR)
            try:
                with open(os.path.join(EMBED_MODEL_DIR, ".model_id"), "w", encoding="utf-8") as mf:
                    mf.write(str(MODEL_ID).strip())
            except OSError:
                pass
            model_source = EMBED_MODEL_DIR
            export_flag = False
        else:
            model_source = EMBED_MODEL_DIR
            export_flag = False

        if dev_info["npu"]:
            try:
                model_temp = OVModelForFeatureExtraction.from_pretrained(model_source, export=export_flag, compile=False)
                model_temp.reshape(1, 128)
                model_temp.to(dev_info["npu"])
                model_temp.compile()
                model_temp.is_static_npu = True
                model_temp.is_pytorch_fallback = False
                print(f"      ✅ OpenVINO Model compiled successfully for Neural Processing Unit ({dev_info['npu']})!")
                model = model_temp
            except Exception as e:
                print(f"      ⚠️ NPU compilation failed: {e}")

        if model is None and dev_info["gpu"]:
            print(f"      * Found Intel GPU ({dev_info['gpu']}), attempting hardware acceleration...")
            try:
                model_temp = OVModelForFeatureExtraction.from_pretrained(model_source, export=export_flag, compile=False)
                model_temp.to(dev_info["gpu"])
                model_temp.compile()
                model_temp.is_static_npu = False
                model_temp.is_pytorch_fallback = False
                print(f"      ✅ OpenVINO Model compiled successfully for System GPU ({dev_info['gpu']})!")
                model = model_temp
            except Exception as e:
                print(f"      ⚠️ GPU compilation failed: {e}")

        if model is None:
            model_temp = OVModelForFeatureExtraction.from_pretrained(model_source, export=export_flag, compile=False)
            model_temp.to(dev_info["cpu"])
            model_temp.compile()
            model_temp.is_static_npu = False
            model_temp.is_pytorch_fallback = False
            print(f"      ✅ OpenVINO Model compiled successfully for {dev_info['cpu']}!")
            model = model_temp
    except Exception as e:
        print(f"      ⚠️ OpenVINO embedding runtime failed ({e}); falling back to PyTorch CPU...")
        from transformers import AutoModel

        model = AutoModel.from_pretrained(MODEL_ID)
        model.eval()
        model.is_static_npu = False
        model.is_pytorch_fallback = True
        print("      ✅ Loaded PyTorch CPU fallback embedding model!")

    return tokenizer, model


def _build_artist_genre_lookup(profile):
    by_id = {}
    by_name = {}
    artist_sources = list((profile.get("artists") or {}).values()) + [profile.get("followed_artists") or []]
    for group in artist_sources:
        for art in group or []:
            if not isinstance(art, dict):
                continue
            genres = [g.strip() for g in (art.get("genres") or []) if isinstance(g, str) and g.strip()]
            if not genres:
                continue
            if art.get("id"):
                by_id[str(art["id"])] = genres
            if art.get("name"):
                by_name[art["name"].strip().lower()] = genres
    return by_id, by_name


def _merge_unique(existing_list, new_items):
    seen = set(existing_list)
    for item in new_items:
        if item and item not in seen:
            seen.add(item)
            existing_list.append(item)


def build_semantic_documents(profile):
    print("\n[2/4] Synthesizing Semantic Text Representations for all tracks...")

    artist_genres_by_id, artist_genres_by_name = _build_artist_genre_lookup(profile)

    # Map every track ID to the ordered unique playlists it appears in
    track_to_playlists = {}
    for pl in profile.get("playlists") or []:
        if not isinstance(pl, dict):
            continue
        pl_name = (pl.get("name") or "").strip()
        if not pl_name:
            continue
        for track in pl.get("tracks") or []:
            if not isinstance(track, dict):
                continue
            tid = track.get("id")
            if tid:
                tid_str = str(tid)
                pl_list = track_to_playlists.setdefault(tid_str, [])
                if pl_name not in pl_list:
                    pl_list.append(pl_name)

    unique_tracks = {}
    fp_to_canonical_tid = {}

    def extract_tracks(track_list):
        for t in track_list or []:
            if not isinstance(t, dict) or not t.get("id"):
                continue
            tid = str(t["id"])
            name = t.get("name") or "Unknown"

            raw_artists = [a for a in (t.get("artists") or []) if isinstance(a, dict) and a.get("name")]
            artist_names = [a["name"] for a in raw_artists]
            fp = get_track_fingerprint(name, artist_names)

            track_genres = []
            for a in raw_artists:
                _merge_unique(track_genres, [g.strip() for g in (a.get("genres") or []) if isinstance(g, str) and g.strip()])
                aid = a.get("id")
                if aid and str(aid) in artist_genres_by_id:
                    _merge_unique(track_genres, artist_genres_by_id[str(aid)])
                aname = a.get("name", "").strip().lower()
                if aname in artist_genres_by_name:
                    _merge_unique(track_genres, artist_genres_by_name[aname])

            release_year = ""
            album = t.get("album")
            if isinstance(album, dict) and album.get("release_date"):
                release_year = str(album["release_date"])[:4]

            explicit_val = t.get("explicit")
            explicit_tag = "Explicit" if explicit_val is True else ("Clean" if explicit_val is False else "")

            playlists_for_tid = track_to_playlists.get(tid, [])
            t_prov = get_track_provider(t)
            sp_id = t.get("spotify_id") if is_valid_spotify_id(t.get("spotify_id")) else (tid if is_valid_spotify_id(tid) else None)
            yt_vid = extract_ytm_video_id(t.get("video_id") or tid)

            added_at = str(t.get("added_at") or "").strip() or None

            if fp not in fp_to_canonical_tid:
                fp_to_canonical_tid[fp] = tid
                pl_list = list(playlists_for_tid)
                prov_set = {"spotify", "ytmusic"} if t_prov == "both" else {t_prov}
                unique_tracks[tid] = {
                    "name": name,
                    "artists": ", ".join(artist_names) if artist_names else "Unknown",
                    "artist_list": list(artist_names),
                    "genres_list": track_genres,
                    "playlist_list": pl_list,
                    "year": release_year,
                    "added_at": added_at,
                    "explicit": explicit_tag or "Clean",
                    "alt_ids": [],
                    "_providers": prov_set,
                    "spotify_id": sp_id,
                    "video_id": yt_vid,
                }
            else:
                canon_tid = fp_to_canonical_tid[fp]
                canon = unique_tracks[canon_tid]
                if tid != canon_tid and tid not in canon["alt_ids"]:
                    canon["alt_ids"].append(tid)
                if not canon.get("artist_list") and artist_names:
                    canon["artist_list"] = list(artist_names)
                if added_at and (not canon.get("added_at") or added_at > str(canon["added_at"])):
                    canon["added_at"] = added_at
                if t_prov == "both":
                    canon["_providers"].update(("spotify", "ytmusic"))
                else:
                    canon["_providers"].add(t_prov)
                if not canon.get("spotify_id") and sp_id:
                    canon["spotify_id"] = sp_id
                if not canon.get("video_id") and yt_vid:
                    canon["video_id"] = yt_vid
                _merge_unique(canon["playlist_list"], playlists_for_tid)
                _merge_unique(canon["genres_list"], track_genres)
                if not canon["year"] and release_year:
                    canon["year"] = release_year
                if explicit_tag == "Explicit":
                    canon["explicit"] = "Explicit"

    tracks_section = profile.get("tracks") or {}
    extract_tracks(tracks_section.get("short_term", []))
    extract_tracks(tracks_section.get("medium_term", []))
    extract_tracks(tracks_section.get("long_term", []))

    for item in profile.get("recently_played") or []:
        if isinstance(item, dict) and item.get("track"):
            extract_tracks([item["track"]])

    extract_tracks(profile.get("short_term_artists_top_tracks", []))
    extract_tracks(profile.get("liked_songs_sample", []))

    for pl in profile.get("playlists") or []:
        if isinstance(pl, dict):
            extract_tracks(pl.get("tracks", []))

    for alb in profile.get("saved_albums") or []:
        if isinstance(alb, dict):
            extract_tracks(alb.get("tracks", []))

    af_map = profile.get("audio_features") or {}
    docs = []
    track_ids = []

    for tid, t in unique_tracks.items():
        genres_list = t.pop("genres_list")
        prov_set = t.pop("_providers", {"spotify"})
        if "spotify" in prov_set and "ytmusic" in prov_set:
            t["provider"] = "both"
        elif "ytmusic" in prov_set:
            t["provider"] = "ytmusic"
        else:
            t["provider"] = "spotify"
        pl_list = t["playlist_list"]
        t["genres"] = ", ".join(genres_list)
        t["playlists"] = ", ".join(pl_list)

        af = {}
        for candidate_id in [tid] + t["alt_ids"]:
            cand_af = af_map.get(candidate_id)
            if is_real_audio_features(cand_af):
                af = cand_af
                break
        t["audio_features"] = af

        doc = f"Track: {t['name']} | Artist: {t['artists']}"
        if t.get("year"):
            doc += f" | Year: {t['year']}"
        if t.get("explicit"):
            doc += f" | Content: {t['explicit']}"
        if t["genres"]:
            doc += f" | Genres: {t['genres']}"

        af_text = format_audio_feature_text(af)
        if af_text:
            doc += f" | {af_text}"

        # Keep playlist membership in metadata for soft co-occurrence, not raw text leakage
        t["doc_hash"] = hashlib.sha256(doc.encode("utf-8")).hexdigest()[:16]
        docs.append(doc)
        track_ids.append(tid)

    return docs, track_ids, unique_tracks


def apply_soft_playlist_cooccurrence(embeddings, track_ids, metadata, weight=0.12, catchall_ratio=0.40):
    """Gently blend track vectors toward curated (non-catch-all) playlist centroids."""
    import numpy as np

    mat = np.asarray(embeddings, dtype=np.float32).copy()
    n_tracks = len(track_ids)
    if n_tracks == 0 or len(mat) != n_tracks or weight <= 0.0:
        return mat

    w = float(max(0.0, min(0.5, weight)))
    tid_to_idx = {str(tid): i for i, tid in enumerate(track_ids)}
    playlist_members = {}
    for tid in track_ids:
        info = metadata.get(str(tid), {})
        for pl_name in info.get("playlist_list") or []:
            clean_pl = str(pl_name or "").strip()
            if clean_pl:
                playlist_members.setdefault(clean_pl, []).append(tid_to_idx[str(tid)])

    max_members = max(2, int(n_tracks * float(catchall_ratio)))
    playlist_centroids = {}
    for pl_name, idxs in playlist_members.items():
        if len(idxs) < 2 or len(idxs) > max_members:
            continue
        centroid = np.mean(mat[idxs], axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm > 1e-8:
            playlist_centroids[pl_name] = centroid / norm

    if not playlist_centroids:
        return mat

    for i, tid in enumerate(track_ids):
        info = metadata.get(str(tid), {})
        member_vecs = [
            playlist_centroids[str(pl).strip()]
            for pl in (info.get("playlist_list") or [])
            if str(pl).strip() in playlist_centroids
        ]
        if not member_vecs:
            continue
        pl_pull = np.mean(member_vecs, axis=0)
        p_norm = float(np.linalg.norm(pl_pull))
        if p_norm > 1e-8:
            pl_pull = pl_pull / p_norm
        blended = ((1.0 - w) * mat[i]) + (w * pl_pull)
        b_norm = float(np.linalg.norm(blended))
        if b_norm > 1e-8:
            mat[i] = blended / b_norm

    return mat


def _build_clap_text_doc(info):
    """Format a clean, genre-first metadata description for CLAP text embedding."""
    raw_name = str(info.get("name") or "Unknown")
    clean_name = re.sub(r"\s*\|.*$", "", raw_name)
    clean_name = re.sub(r"\s+", " ", clean_name).strip() or raw_name
    raw_artist = str(info.get("artists") or "Unknown")
    clean_artist = re.sub(r"(?i)(?:,\s*)?\b\d+(?:\.\d+)?\s*[kmb]?\s+views?\b", "", raw_artist)
    clean_artist = re.sub(r"\s+", " ", clean_artist).strip(" ,") or raw_artist

    parts = []
    genres = str(info.get("genres") or "").strip()
    if genres:
        parts.append(f"Music genres: {genres}")
    parts.append(f"Track: {clean_name} by {clean_artist}")
    if info.get("year"):
        parts.append(f"Year: {info['year']}")
    af_text = format_audio_feature_text(info.get("audio_features") or {})
    if af_text:
        parts.append(af_text)
    return ". ".join(parts)


def inherit_artist_genres(track_ids, metadata, min_majority=0.60):
    """For untagged tracks, inherit dominant macro_genre & top tags from same-artist tagged tracks."""
    artist_macros = {}
    artist_tags = {}
    for tid in track_ids:
        info = metadata.get(str(tid), {})
        primary_artist = _extract_primary_artist(info.get("artist_list") or info.get("artists")).lower()
        if not primary_artist or primary_artist in ("unknown", "various artists"):
            continue
        macro = str(info.get("macro_genre") or "").strip().lower()
        genres_str = str(info.get("genres") or "").strip()
        if not macro or not genres_str:
            continue
        artist_macros.setdefault(primary_artist, {})
        artist_macros[primary_artist][macro] = artist_macros[primary_artist].get(macro, 0) + 1
        artist_tags.setdefault(primary_artist, {})
        for g in (x.strip().lower() for x in genres_str.split(",") if x.strip()):
            artist_tags[primary_artist][g] = artist_tags[primary_artist].get(g, 0) + 1

    inherited = 0
    for tid in track_ids:
        info = metadata.get(str(tid), {})
        if (info.get("genres") or "").strip() and (info.get("macro_genre") or "").strip():
            continue
        primary_artist = _extract_primary_artist(info.get("artist_list") or info.get("artists")).lower()
        if primary_artist not in artist_macros:
            continue
        m_counts = artist_macros[primary_artist]
        total = sum(m_counts.values())
        top_macro, top_cnt = max(m_counts.items(), key=lambda x: x[1])
        if total >= 1 and (top_cnt / float(total)) >= float(min_majority):
            info["macro_genre"] = top_macro
            if not (info.get("genres") or "").strip():
                top_g = [g for g, _ in sorted(artist_tags[primary_artist].items(), key=lambda x: -x[1])[:3]]
                if top_macro not in top_g:
                    top_g = [top_macro] + top_g[:2]
                info["genres"] = ", ".join(top_g[:3])
            inherited += 1

    if inherited:
        print(f"      🏷️ Inherited artist genres for {inherited} untagged/previewless tracks.")
    return inherited


def enrich_missing_genres_with_ollama(track_indices, track_ids, metadata, prefs=None, batch_size=20, timeout=30):
    """Tag tracks still missing genres using batched local Ollama inference."""
    import requests

    need = [i for i in track_indices if not (metadata[track_ids[i]].get("genres") or "").strip()]
    if not need:
        return 0

    eff_prefs = prefs or get_effective_preferences()
    if str(eff_prefs.get("llm_backend") or "").strip().lower() != "ollama":
        return 0

    base_url = _sanitize_llm_url(
        eff_prefs.get("ollama_url"),
        default=getattr(config, "DEFAULT_OLLAMA_URL", "http://127.0.0.1:11434"),
    )
    model = str(eff_prefs.get("ollama_model") or getattr(config, "DEFAULT_OLLAMA_MODEL", "qwen3:8b")).strip()
    if not model:
        return 0

    sys_prompt = (
        "You classify songs into accurate musical genres, eras, and styles. "
        "Return ONLY valid JSON of the form {\"tags\": {\"<id>\": \"genre1, genre2, style\"}} "
        "with 2 to 4 concise lowercase comma-separated musical tags per id "
        "(e.g. 'city pop, 80s j-pop, funk pop' or 'classical, romantic orchestral, waltz')."
    )

    updated = 0
    for start in range(0, len(need), batch_size):
        chunk = need[start : start + batch_size]
        items = []
        for idx in chunk:
            info = metadata[track_ids[idx]]
            clean_name = re.sub(r"\s*\|.*$", "", str(info.get("name") or "")).strip()[:90]
            clean_artist = re.sub(r"(?i)(?:,\s*)?\b\d+(?:\.\d+)?\s*[kmb]?\s+views?\b", "", str(info.get("artists") or "")).strip(" ,")[:70]
            items.append({"id": str(idx), "title": clean_name, "artist": clean_artist})

        try:
            resp = requests.post(
                f"{base_url}/api/chat",
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": json.dumps({"tracks": items}, ensure_ascii=False)},
                    ],
                    "stream": False,
                    "think": False,
                    "format": "json",
                    "options": {"temperature": 0.1, "num_predict": 800},
                },
                timeout=timeout,
                allow_redirects=False,
            )
            if resp.status_code != 200:
                continue
            content = ((resp.json().get("message") or {}).get("content") or "").strip()
            if not content:
                continue
            parsed = json.loads(content)
            tag_map = parsed.get("tags") if isinstance(parsed, dict) and isinstance(parsed.get("tags"), dict) else parsed
            if not isinstance(tag_map, dict):
                continue
            for idx in chunk:
                raw_tags = tag_map.get(str(idx))
                if isinstance(raw_tags, list):
                    raw_tags = ", ".join(str(x).strip() for x in raw_tags if str(x).strip())
                if isinstance(raw_tags, str):
                    clean_tags = ", ".join(t.strip().lower() for t in raw_tags.split(",") if t.strip())[:120]
                    if clean_tags:
                        metadata[track_ids[idx]]["genres"] = clean_tags
                        updated += 1
        except requests.RequestException as e:
            print(f"      ⚠️ Ollama genre enrichment skipped ({e}).")
            break
        except Exception:
            continue

    if updated:
        print(f"      🏷️ Enriched genres via Ollama for {updated}/{len(need)} previewless tracks.")
    return updated


def _center_and_normalize(mat):
    import numpy as np

    arr = np.nan_to_num(np.asarray(mat, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if len(arr) == 0:
        return arr
    if len(arr) >= 3:
        arr = arr - np.mean(arr, axis=0, keepdims=True)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    return (arr / norms).astype(np.float32)


def align_text_to_audio_manifold(audio_centered, text_centered_audio, text_centered_all, alpha=15.0):
    """Project CLAP text embeddings onto the centered CLAP audio manifold via paired Ridge regression."""
    import numpy as np

    all_t = np.nan_to_num(np.asarray(text_centered_all, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if len(audio_centered) < 20 or len(audio_centered) != len(text_centered_audio) or len(all_t) == 0:
        return all_t

    from sklearn.linear_model import Ridge

    x_train = np.nan_to_num(np.asarray(text_centered_audio, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_train = np.nan_to_num(np.asarray(audio_centered, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    reg = Ridge(alpha=float(alpha), fit_intercept=False)
    reg.fit(x_train, y_train)
    proj = np.nan_to_num(reg.predict(all_t).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(proj, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    return (proj / norms).astype(np.float32)


def _load_clap_audio_cache(cache_path, expected_model_id=None):
    import numpy as np

    out = {}
    if not os.path.exists(cache_path):
        return out
    target_id = str(expected_model_id or getattr(config, "CLAP_MODEL_ID", "laion/clap-htsat-unfused")).strip()
    try:
        with np.load(cache_path, allow_pickle=False) as d:
            if "model_id" in d:
                cached_id = d["model_id"]
                if hasattr(cached_id, "item"):
                    cached_id = cached_id.item()
                if str(cached_id or "").strip() != target_id:
                    return {}
            fps = d["fingerprints"]
            vecs = d["vectors"]
            if len(fps) == len(vecs):
                for fp, vec in zip(fps, vecs):
                    arr = np.asarray(vec, dtype=np.float32)
                    if arr.ndim == 1 and np.all(np.isfinite(arr)):
                        out[str(fp)] = arr
    except Exception:
        return {}
    return out


def _save_clap_audio_cache(cache_path, cache_dict, model_id=None):
    import numpy as np

    if not cache_dict:
        return
    valid_fps = []
    valid_vecs = []
    expected_dim = None
    for k, raw_v in cache_dict.items():
        arr = np.asarray(raw_v, dtype=np.float32).reshape(-1)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            continue
        if expected_dim is None:
            expected_dim = arr.size
        if arr.size != expected_dim:
            continue
        valid_fps.append(str(k))
        valid_vecs.append(arr)
    if not valid_vecs:
        return
    target_id = str(model_id or getattr(config, "CLAP_MODEL_ID", "laion/clap-htsat-unfused")).strip()
    fps = np.array(valid_fps)
    vecs = np.vstack(valid_vecs).astype(np.float32)
    with atomic_output_file(cache_path, binary=True) as f:
        np.savez(f, fingerprints=fps, vectors=vecs, model_id=np.array(target_id))


def _enrich_and_embed_clap(to_embed_indices, docs, track_ids, metadata):
    """Enrich missing audio/DSP telemetry from Deezer 30s previews and embed via CLAP with bounded RAM."""
    import threading
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    import numpy as np
    import requests

    stage1_dir = os.path.join(ROOT_DIR, "01_Data_Extractor")
    if stage1_dir not in sys.path:
        sys.path.insert(0, stage1_dir)

    import deezer_audio_client as dz
    from clap_embedder import (
        CLAP_DIM,
        embed_audio_waveform,
        embed_texts_clap,
        get_clap_model,
        map_tags_to_macro_genres,
        tag_audio_embeddings,
    )

    deezer_cache = dz.load_deezer_cache()
    album_genres_cache = dz.load_deezer_album_genres_cache()
    dsp_cache = dz.load_dsp_cache()
    audio_cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clap_audio_cache.npz")
    clap_model_id = getattr(config, "CLAP_MODEL_ID", "laion/clap-htsat-unfused")
    raw_audio_cache = _load_clap_audio_cache(audio_cache_path, expected_model_id=clap_model_id)
    raw_audio_dirty = False
    cache_lock = threading.Lock()
    tls = threading.local()
    created_sessions = []
    sessions_lock = threading.Lock()

    def _get_thread_session():
        sess = getattr(tls, "session", None)
        if sess is None:
            sess = requests.Session()
            tls.session = sess
            with sessions_lock:
                created_sessions.append(sess)
        return sess

    processor, model, device = get_clap_model()
    print(f"\n[3/4] Fetching Deezer 30s previews & running CLAP + DSP on {len(to_embed_indices)} tracks...")

    audio_vectors = {}
    audio_indices = []
    text_fallback_indices = []

    def _fetch_track_audio(orig_idx):
        tid = track_ids[orig_idx]
        info = metadata[tid]
        name = info.get("name", "")
        artist_src = info.get("artist_list") or info.get("artists", "")
        artist = info.get("artists", "")
        fp = get_track_fingerprint(name, artist_src)

        with cache_lock:
            cached_dz = deezer_cache.get(fp)
            cached_dsp = dsp_cache.get(fp)
            cached_raw = raw_audio_cache.get(fp)

        if cached_raw is not None and len(cached_raw) == CLAP_DIM and np.all(np.isfinite(cached_raw)):
            return orig_idx, cached_dz or {}, None, cached_dsp if is_real_audio_features(cached_dsp) else None, cached_raw, fp

        sess = _get_thread_session()
        if cached_dz is None or (isinstance(cached_dz, dict) and not cached_dz.get("found") and cached_dz.get("v") != 2):
            cached_dz = dz.search_deezer_track(name, artist, session=sess, cache=None)
            if isinstance(cached_dz, dict) and not cached_dz.get("_transient_error"):
                with cache_lock:
                    deezer_cache[fp] = cached_dz

        wav = None
        if isinstance(cached_dz, dict) and cached_dz.get("found"):
            wav, fresh_url = dz.download_preview_waveform(
                cached_dz.get("preview_url", ""),
                deezer_id=cached_dz.get("deezer_id"),
                target_sr=48000,
                session=sess,
            )
            if fresh_url and fresh_url != cached_dz.get("preview_url"):
                with cache_lock:
                    cached_dz = dict(cached_dz, preview_url=fresh_url)
                    deezer_cache[fp] = cached_dz

        dsp_af = None
        if is_real_audio_features(cached_dsp):
            dsp_af = cached_dsp
        elif wav is not None:
            try:
                dsp_af = dz.extract_dsp_audio_features(wav, sr=48000, deezer_bpm=(cached_dz or {}).get("bpm"))
                if is_real_audio_features(dsp_af):
                    with cache_lock:
                        dsp_cache[fp] = dsp_af
            except Exception:
                dsp_af = None

        return orig_idx, cached_dz or {}, wav, dsp_af, None, fp

    # Bounded sliding window (max 8 waveforms in flight) prevents OOM on large libraries
    max_in_flight = 8
    done_cnt = 0
    total_cnt = len(to_embed_indices)
    idx_iter = iter(to_embed_indices)
    in_flight = {}

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in range(min(max_in_flight, total_cnt)):
                nxt = next(idx_iter, None)
                if nxt is not None:
                    in_flight[pool.submit(_fetch_track_audio, nxt)] = nxt

            while in_flight:
                done_set, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done_set:
                    fallback_idx = in_flight.pop(fut)
                    done_cnt += 1
                    try:
                        orig_idx, dz_info, wav, dsp_af, cached_raw, fp = fut.result()
                    except Exception:
                        text_fallback_indices.append(fallback_idx)
                        nxt = next(idx_iter, None)
                        if nxt is not None:
                            in_flight[pool.submit(_fetch_track_audio, nxt)] = nxt
                        continue

                    tid = track_ids[orig_idx]
                    info = metadata[tid]

                    if dz_info.get("found"):
                        rel_date = str(dz_info.get("release_date") or "")[:4]
                        if not info.get("year") and rel_date.isdigit():
                            info["year"] = rel_date

                    if not is_real_audio_features(info.get("audio_features")) and is_real_audio_features(dsp_af):
                        info["audio_features"] = dsp_af

                    if cached_raw is not None:
                        audio_vectors[orig_idx] = cached_raw
                        audio_indices.append(orig_idx)
                        info["embed_source"] = "clap_audio"
                    elif wav is not None:
                        try:
                            vec = embed_audio_waveform(wav, processor, model, device=device, max_windows=3, sr=48000)
                            if vec is not None and len(vec) == CLAP_DIM and np.all(np.isfinite(vec)):
                                audio_vectors[orig_idx] = vec
                                audio_indices.append(orig_idx)
                                info["embed_source"] = "clap_audio"
                                with cache_lock:
                                    raw_audio_cache[fp] = vec
                                raw_audio_dirty = True
                            else:
                                text_fallback_indices.append(orig_idx)
                        except Exception:
                            text_fallback_indices.append(orig_idx)
                    else:
                        text_fallback_indices.append(orig_idx)

                    # Release waveform reference immediately before submitting next download
                    wav = None
                    nxt = next(idx_iter, None)
                    if nxt is not None:
                        in_flight[pool.submit(_fetch_track_audio, nxt)] = nxt

                    if done_cnt % 50 == 0 or done_cnt == total_cnt:
                        print(
                            f"      ... processed {done_cnt}/{total_cnt} tracks "
                            f"(audio: {len(audio_indices)}, text fallback: {len(text_fallback_indices)})",
                            flush=True,
                        )
    finally:
        for s in created_sessions:
            try:
                s.close()
            except Exception:
                pass
        with cache_lock:
            dz.save_deezer_cache(deezer_cache)
            dz.save_dsp_cache(dsp_cache)
            if raw_audio_dirty:
                _save_clap_audio_cache(audio_cache_path, raw_audio_cache, model_id=clap_model_id)

    # Tier 2: Enrich tracks missing native provider genres using Deezer editorial album genres (cached per album_id)
    track_macro_hints = {}
    album_ids_to_fetch = []
    seen_aids = set()
    for orig_idx in to_embed_indices:
        tid = track_ids[orig_idx]
        info = metadata[tid]
        existing_g = (info.get("genres") or "").strip()
        if existing_g:
            macros = map_tags_to_macro_genres(existing_g)
            if macros:
                track_macro_hints[orig_idx] = macros
                info["macro_genre"] = macros[0]
            continue
        fp = get_track_fingerprint(info.get("name", ""), info.get("artists", ""))
        dz_entry = deezer_cache.get(fp) or {}
        aid = dz_entry.get("album_id")
        if aid:
            aid_str = str(aid)
            if aid_str not in album_genres_cache and aid_str not in seen_aids:
                seen_aids.add(aid_str)
                album_ids_to_fetch.append(aid_str)

    if album_ids_to_fetch:
        print(f"      🏷️ Fetching Deezer editorial album genres for {len(album_ids_to_fetch)} unique albums...")
        with requests.Session() as sess_g:
            for done_a, aid_str in enumerate(album_ids_to_fetch, 1):
                dz.fetch_deezer_album_genres(aid_str, session=sess_g, cache=album_genres_cache)
                if done_a % 100 == 0 or done_a == len(album_ids_to_fetch):
                    print(f"      ... fetched {done_a}/{len(album_ids_to_fetch)} album genres", flush=True)
        dz.save_deezer_album_genres_cache(album_genres_cache)

    # Apply Deezer editorial genres -> universal macro-genres
    dz_genre_hits = 0
    for orig_idx in to_embed_indices:
        if orig_idx in track_macro_hints:
            continue
        tid = track_ids[orig_idx]
        info = metadata[tid]
        fp = get_track_fingerprint(info.get("name", ""), info.get("artists", ""))
        aid = (deezer_cache.get(fp) or {}).get("album_id")
        if not aid:
            continue
        dz_genres = album_genres_cache.get(str(aid)) or []
        if dz_genres:
            macros = map_tags_to_macro_genres(dz_genres)
            if macros:
                track_macro_hints[orig_idx] = macros
                info["macro_genre"] = macros[0]
                dz_genre_hits += 1
            if not (info.get("genres") or "").strip():
                info["genres"] = ", ".join(g.lower() for g in dz_genres[:3])
    if dz_genre_hits:
        print(f"      🏷️ Mapped {dz_genre_hits} tracks to global macro-genres via Deezer editorial metadata.")

    # Tier 4: Zero-shot CLAP subgenre tagging (scoped to known macro-genre when available)
    if audio_indices:
        # Only tag tracks missing genres OR having only broad macro tags (< 3 tags)
        need_tag_idx = [
            i
            for i in audio_indices
            if len([t for t in str(metadata[track_ids[i]].get("genres") or "").split(",") if t.strip()]) < 3
        ]
        if need_tag_idx:
            mat = np.vstack([audio_vectors[i] for i in need_tag_idx])
            hints_list = [track_macro_hints.get(i) for i in need_tag_idx]
            tag_lists = tag_audio_embeddings(
                mat, processor, model, device=device, top_k=3, macro_hints=hints_list
            )
            for idx_pos, orig_idx in enumerate(need_tag_idx):
                info = metadata[track_ids[orig_idx]]
                promoted_macro = tag_lists[idx_pos][0] if tag_lists[idx_pos] else ""
                if promoted_macro:
                    info["macro_genre"] = promoted_macro
                existing = [t.strip().lower() for t in str(info.get("genres") or "").split(",") if t.strip()]
                merged = list(existing)
                for tag in tag_lists[idx_pos]:
                    if tag.lower() not in merged:
                        merged.append(tag.lower())
                    if len(merged) >= 3:
                        break
                info["genres"] = ", ".join(merged)

    # Inherit dominant genres from same-artist tagged tracks before Ollama fallback
    inherit_artist_genres(track_ids, metadata)

    # Tier 3: Enrich genres for previewless tracks via local Ollama before CLAP text encoding
    if text_fallback_indices:
        enrich_missing_genres_with_ollama(text_fallback_indices, track_ids, metadata)
        for orig_idx in text_fallback_indices:
            info = metadata[track_ids[orig_idx]]
            if not info.get("macro_genre") and (info.get("genres") or "").strip():
                macros = map_tags_to_macro_genres(info["genres"])
                if macros:
                    info["macro_genre"] = macros[0]

    # Encode clean genre-first metadata for ALL tracks, then Ridge-align text onto the audio manifold
    ordered_indices = audio_indices + text_fallback_indices
    result_vecs = {}
    if ordered_indices:
        all_text_docs = [_build_clap_text_doc(metadata[track_ids[i]]) for i in ordered_indices]
        raw_text_mat = embed_texts_clap(all_text_docs, processor, model, device=device)
        text_centered = _center_and_normalize(raw_text_mat)
        pos_by_idx = {orig_idx: pos for pos, orig_idx in enumerate(ordered_indices)}

        w_text = float(getattr(config, "CLAP_TEXT_BLEND_WEIGHT", 0.28))
        ridge_alpha = float(getattr(config, "CLAP_RIDGE_ALPHA", 15.0))
        if len(audio_indices) >= 3:
            audio_mat = np.vstack([audio_vectors[i] for i in audio_indices])
            audio_centered = _center_and_normalize(audio_mat)
            text_centered_audio = np.vstack([text_centered[pos_by_idx[i]] for i in audio_indices])
            text_aligned = align_text_to_audio_manifold(
                audio_centered, text_centered_audio, text_centered, alpha=ridge_alpha
            )
            for pos_a, orig_idx in enumerate(audio_indices):
                t_vec = text_aligned[pos_by_idx[orig_idx]]
                blended = ((1.0 - w_text) * audio_centered[pos_a]) + (w_text * t_vec)
                b_norm = float(np.linalg.norm(blended))
                if b_norm > 1e-8:
                    blended = blended / b_norm
                result_vecs[orig_idx] = blended.astype(np.float32)
        elif audio_indices:
            text_aligned = text_centered
            for orig_idx in audio_indices:
                a_vec = np.nan_to_num(np.asarray(audio_vectors[orig_idx], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                a_norm = float(np.linalg.norm(a_vec))
                result_vecs[orig_idx] = (a_vec / a_norm if a_norm > 1e-8 else a_vec).astype(np.float32)
        else:
            text_aligned = text_centered

        for orig_idx in text_fallback_indices:
            result_vecs[orig_idx] = text_aligned[pos_by_idx[orig_idx]].astype(np.float32)
            metadata[track_ids[orig_idx]]["embed_source"] = "clap_text"

        print(
            f"      🧬 Ridge-aligned & blended {len(audio_indices)} audio tracks "
            f"(text weight={w_text:.2f}, alpha={ridge_alpha:g}) + {len(text_fallback_indices)} aligned text tracks."
        )

    return result_vecs, CLAP_DIM


def main():
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Music Taste Analyzer - Stage 2 Incremental Vectorizer")
    parser.add_argument("--force", action="store_true", help="Re-embed all tracks ignoring incremental hash cache")
    parser.add_argument(
        "--provider",
        choices=["spotify", "ytmusic", "unified"],
        default=None,
        help="Music provider profile to vectorize (default: active preference)",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "clap", "minilm"],
        default="auto",
        help="Embedding backend: clap (audio+text 512-D) or minilm (OpenVINO text 384-D)",
    )
    args = parser.parse_args()

    import numpy as np

    prefs = get_effective_preferences()
    backend = prefs.get("embed_backend", "minilm") if args.backend == "auto" else args.backend
    if backend not in ("clap", "minilm"):
        backend = "minilm"
    coocc_weight = float(prefs.get("playlist_cooccurrence_weight", 0.12))
    catchall_ratio = float(getattr(config, "CATCHALL_PLAYLIST_RATIO", 0.40))

    print("==================================================")
    print(f" Music Taste Analyzer - Stage 2 Vectorizer ({backend.upper()})")
    print("==================================================")

    eff_provider = args.provider or prefs.get("active_provider", "spotify")
    stage1_dir = os.path.join(ROOT_DIR, "01_Data_Extractor")
    profile = load_merged_music_profile(stage1_dir=stage1_dir, provider=eff_provider)
    if not isinstance(profile, dict):
        print(f"❌ Error: Could not load a valid Stage 1 profile for provider '{eff_provider}' in {stage1_dir}")
        print("Please ensure you run Stage 1 first!")
        sys.exit(1)

    docs, track_ids, metadata = build_semantic_documents(profile)
    print(f"      🎵 Prepared {len(docs)} unique track records.")
    if not docs:
        print("❌ Error: No tracks available to vectorize. Check Stage 1 output.")
        sys.exit(1)

    clap_id = getattr(config, "CLAP_MODEL_ID", "laion/clap-htsat-unfused") if backend == "clap" else ""
    cache_signature = f"{backend}:v4:{clap_id or MODEL_ID}"
    if backend == "clap":
        cache_signature += f":{config.CLAP_TEXT_BLEND_WEIGHT}:{config.CLAP_RIDGE_ALPHA}"
    for tid in track_ids:
        metadata[tid]["embed_backend"] = backend
        metadata[tid]["doc_hash"] = hashlib.sha256(
            f"{cache_signature}::{metadata[tid]['doc_hash']}".encode("utf-8")
        ).hexdigest()[:16]

    base_dir = os.path.dirname(os.path.abspath(__file__))
    npz_path = os.path.join(base_dir, "taste_vectors.npz")
    meta_path = os.path.join(base_dir, "track_metadata.json")

    cached_vectors = {}
    expected_dim = 512 if backend == "clap" else 384
    if not args.force and os.path.exists(npz_path) and os.path.exists(meta_path):
        try:
            with np.load(npz_path) as old_data:
                # Processed vectors already include playlist influence; never blend them again.
                old_embs = np.array(old_data["base_embeddings"])
                old_tids = [str(t) for t in old_data["track_ids"]]
                old_backend = (
                    str(old_data["embed_backend"])
                    if "embed_backend" in old_data
                    else ("clap" if old_embs.shape[1] == 512 else "minilm")
                )
            old_meta = load_json_safe(meta_path, default={}) or {}
            if old_backend == backend and len(old_embs) == len(old_tids) and len(old_embs) > 0 and old_embs.shape[1] == expected_dim:
                for idx, old_tid in enumerate(old_tids):
                    old_hash = (old_meta.get(old_tid) or {}).get("doc_hash")
                    if old_hash:
                        cached_vectors[old_tid] = (old_hash, old_embs[idx], old_meta.get(old_tid) or {})
        except Exception as e:
            print(f"      ⚠️ Could not read previous vector cache ({e}); re-embedding all tracks.")
            cached_vectors = {}

    final_rows = [None] * len(track_ids)
    to_embed_indices = []
    reused_count = 0

    for idx, tid in enumerate(track_ids):
        cur_hash = metadata[tid]["doc_hash"]
        cached = cached_vectors.get(tid)
        if cached and cached[0] == cur_hash and len(cached[1]) == expected_dim:
            final_rows[idx] = cached[1]
            reused_count += 1
        else:
            to_embed_indices.append(idx)

    # Centering and Ridge alignment depend on the whole library, not just changed tracks.
    clap_full_rebuild = backend == "clap" and (bool(to_embed_indices) or cached_vectors.keys() != set(track_ids))
    if clap_full_rebuild:
        to_embed_indices = list(range(len(track_ids)))
        reused_count = 0
    else:
        for idx, tid in enumerate(track_ids):
            if idx in to_embed_indices:
                continue
            cached = cached_vectors.get(tid)
            if not cached:
                continue
            prev_info = cached[2]
            if not is_real_audio_features(metadata[tid].get("audio_features")) and is_real_audio_features(prev_info.get("audio_features")):
                metadata[tid]["audio_features"] = prev_info["audio_features"]
            if not (metadata[tid].get("genres") or "").strip() and (prev_info.get("genres") or "").strip():
                metadata[tid]["genres"] = prev_info["genres"]
            if not (metadata[tid].get("macro_genre") or "").strip() and (prev_info.get("macro_genre") or "").strip():
                metadata[tid]["macro_genre"] = prev_info["macro_genre"]
            if not (metadata[tid].get("year") or "").strip() and (prev_info.get("year") or "").strip():
                metadata[tid]["year"] = prev_info["year"]
            if prev_info.get("embed_source"):
                metadata[tid]["embed_source"] = prev_info["embed_source"]

    if reused_count > 0:
        print(f"      ⚡ Incremental Cache: Reused {reused_count} unchanged track vectors ({len(to_embed_indices)} new/updated).")

    if to_embed_indices:
        if backend == "clap":
            clap_vecs, _ = _enrich_and_embed_clap(to_embed_indices, docs, track_ids, metadata)
            for orig_idx, vec in clap_vecs.items():
                final_rows[orig_idx] = vec
        else:
            import torch

            tokenizer, model = get_openvino_model()
            print(f"\n[3/4] Vectorizing {len(to_embed_indices)} tracks via Intel OpenVINO Engine...")
            is_static = getattr(model, "is_static_npu", False)
            batch_size = 1 if is_static else 16
            embedded_chunks = []
            to_embed_docs = [docs[i] for i in to_embed_indices]

            with torch.no_grad():
                for i in range(0, len(to_embed_docs), batch_size):
                    batch = to_embed_docs[i : i + batch_size]

                    if is_static:
                        encoded_input = tokenizer(
                            batch,
                            padding="max_length",
                            max_length=128,
                            truncation=True,
                            return_tensors="pt",
                        )
                    else:
                        encoded_input = tokenizer(
                            batch,
                            padding=True,
                            max_length=256,
                            truncation=True,
                            return_tensors="pt",
                        )

                    try:
                        model_output = model(**encoded_input)
                    except Exception as rt_exc:
                        if not getattr(model, "is_pytorch_fallback", False):
                            print(f"      ⚠️ OpenVINO runtime inference error ({rt_exc}); switching to PyTorch CPU fallback...")
                            from transformers import AutoModel

                            model = AutoModel.from_pretrained(MODEL_ID)
                            model.eval()
                            model.is_static_npu = False
                            model.is_pytorch_fallback = True
                            is_static = False
                            model_output = model(**encoded_input)
                        else:
                            raise
                    sentence_embeddings = mean_pooling(model_output, encoded_input["attention_mask"])
                    sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
                    arr_chunk = np.nan_to_num(sentence_embeddings.detach().cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
                    embedded_chunks.append(arr_chunk)

                    if (i > 0 and i % 160 == 0) or (i + batch_size >= len(to_embed_docs)):
                        print(f"      ... embedded {min(i + batch_size, len(to_embed_docs))} / {len(to_embed_docs)} tracks")

            new_matrix = np.vstack(embedded_chunks)
            for pos, orig_idx in enumerate(to_embed_indices):
                final_rows[orig_idx] = new_matrix[pos]
                metadata[track_ids[orig_idx]]["embed_source"] = "minilm_text"
    else:
        print(f"\n[3/4] ⚡ All track vectors unchanged — skipping {backend.upper()} inference!")

    base_embeddings = np.nan_to_num(np.vstack(final_rows).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    embeddings_matrix = base_embeddings
    if coocc_weight > 0.0:
        print(f"      🎚️ Blending soft playlist co-occurrence (weight={coocc_weight:.2f}, catch-all>{int(catchall_ratio*100)}%)...")
        embeddings_matrix = apply_soft_playlist_cooccurrence(
            embeddings_matrix,
            track_ids,
            metadata,
            weight=coocc_weight,
            catchall_ratio=catchall_ratio,
        )

    print("\n[4/4] Generating Output Artifacts...")
    print(f"      ✅ Generated Taste Vector Matrix of shape: {embeddings_matrix.shape}")

    with atomic_output_file(npz_path, binary=True) as f:
        np.savez(
            f,
            embeddings=embeddings_matrix,
            base_embeddings=base_embeddings,
            track_ids=np.array(track_ids),
            embed_backend=np.array(backend),
        )

    atomic_write_json(meta_path, metadata, indent=2)

    print("      ✅ Saved 'taste_vectors.npz' and 'track_metadata.json'")
    print("\n🚀 Vectorizer Complete! You are ready for the Clustering Engine.")


if __name__ == "__main__":
    main()
