import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT_DIR, THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config
from core.io_utils import atomic_write_json, configure_utf8_stdio, load_json_safe
from core.playlist_utils import (
    _extract_artist_names_lower,
    _extract_primary_artist,
    get_track_fingerprint,
    is_real_audio_features,
    load_merged_music_profile,
    matches_avoided_artist,
    matches_avoided_genre,
    normalize_avoid_list,
    parse_spotify_timestamp,
)
from core.preferences import _sanitize_llm_url, get_effective_preferences, load_user_preferences


def load_extended_history(profile, stage1_dir=None):
    """
    Load extended streaming history directly from Stage 1's extended_history_stats.json
    (or legacy embedded profile['extended_history']), returning (by_id, by_fingerprint).
    """
    s1_dir = stage1_dir or os.path.join(ROOT_DIR, "01_Data_Extractor")
    stats_path = os.path.join(s1_dir, "extended_history_stats.json")
    raw_history = load_json_safe(stats_path)
    if not isinstance(raw_history, dict):
        raw_history = (profile or {}).get("extended_history")
    if not isinstance(raw_history, dict):
        return {}, {}

    by_id = {}
    by_fp = {}

    for key, record in raw_history.items():
        if not isinstance(record, dict):
            continue
        key_str = str(key)
        if ":::" not in key_str:
            by_id[key_str] = record

        fp = record.get("fingerprint") or get_track_fingerprint(
            record.get("track_name", ""),
            record.get("artist_name", ""),
        )
        if fp:
            if fp not in by_fp:
                by_fp[fp] = {
                    "stream_timestamps": list(record.get("stream_timestamps") or []),
                    "play_count": int(record.get("play_count", 0) or 0),
                    "skip_count": int(record.get("skip_count", 0) or 0),
                }
            else:
                by_fp[fp]["stream_timestamps"].extend(record.get("stream_timestamps") or [])
                by_fp[fp]["play_count"] += int(record.get("play_count", 0) or 0)
                by_fp[fp]["skip_count"] += int(record.get("skip_count", 0) or 0)

    return by_id, by_fp


def filter_excluded_tracks(track_ids, metadata, avoid_artists=None, avoid_genres=None):
    """Filter out tracks matching avoided artists or avoided genres for taste model construction."""
    norm_artists = normalize_avoid_list(avoid_artists)
    norm_genres = normalize_avoid_list(avoid_genres)
    if not norm_artists and not norm_genres:
        return list(range(len(track_ids))), set()

    kept_indices = []
    excluded_ids = set()
    for idx, raw_tid in enumerate(track_ids):
        tid = str(raw_tid)
        info = metadata.get(tid, {})
        artist_src = info.get("artist_list") or info.get("artists", "")
        if matches_avoided_artist(artist_src, norm_artists) or matches_avoided_genre(
            info.get("genres", ""), norm_genres
        ):
            excluded_ids.add(tid)
        else:
            kept_indices.append(idx)
    return kept_indices, excluded_ids


def load_penalized_artists():
    """Merge artist weight penalties from config.py and optional user_preferences.json."""
    merged = {}
    for source in (
        getattr(config, "PENALIZED_ARTISTS", {}) or {},
        (load_user_preferences().get("penalized_artists") or {}),
    ):
        if isinstance(source, dict):
            for name, mult in source.items():
                clean_name = str(name or "").strip().lower()
                if not clean_name:
                    continue
                try:
                    merged[clean_name] = max(0.0, float(mult))
                except (TypeError, ValueError):
                    continue
    return merged


def apply_artist_penalties(artists_value, weight, penalized_artists):
    """Apply exact (case-insensitive) artist weight multipliers without substring or comma-name bugs."""
    if not penalized_artists or not artists_value:
        return weight
    track_artists = _extract_artist_names_lower(artists_value)
    adjusted = weight
    seen = set()
    for art in track_artists:
        if art in penalized_artists and art not in seen:
            seen.add(art)
            adjusted *= penalized_artists[art]
    return adjusted


def _collect_track_history(tid_str, meta, history_by_id, history_by_fp):
    """Union stream timestamps and counts across ID, alt_ids, and normalized fingerprint."""
    candidate_ids = [tid_str] + [str(a) for a in (meta.get("alt_ids") or [])]
    timestamps = []
    id_plays = 0
    id_skips = 0
    for cid in candidate_ids:
        rec = history_by_id.get(cid)
        if rec:
            if rec.get("stream_timestamps"):
                timestamps.extend(rec["stream_timestamps"])
            id_plays += int(rec.get("play_count", 0) or 0)
            id_skips += int(rec.get("skip_count", 0) or 0)

    fp = get_track_fingerprint(meta.get("name", ""), meta.get("artist_list") or meta.get("artists", ""))
    fp_rec = history_by_fp.get(fp)
    fp_plays = 0
    fp_skips = 0
    if fp_rec:
        if fp_rec.get("stream_timestamps"):
            timestamps.extend(fp_rec["stream_timestamps"])
        fp_plays = int(fp_rec.get("play_count", 0) or 0)
        fp_skips = int(fp_rec.get("skip_count", 0) or 0)

    matched_plays = max(id_plays, fp_plays)
    matched_skips = max(id_skips, fp_skips)
    return set(timestamps), matched_plays, matched_skips


def compute_recency_weights(
    track_ids,
    metadata,
    profile,
    history_by_id=None,
    history_by_fp=None,
    penalized_artists=None,
    half_life_days=None,
    now=None,
    skip_penalty_enabled=True,
    skip_ratios_out=None,
    era_start=None,
    era_end=None,
):
    """Calculate strongly recency-biased, time-decayed clustering weights for each vectorized track."""
    if half_life_days is None:
        half_life_days = float(getattr(config, "EXTENDED_HISTORY_HALF_LIFE_DAYS", 120.0))
    if era_start is not None and era_end is not None and int(era_start) > int(era_end):
        raise ValueError(f"era_start ({era_start}) cannot exceed era_end ({era_end}).")

    real_now = now or datetime.now(timezone.utc)
    is_historical_era = era_end is not None and int(era_end) < real_now.year
    now_dt = datetime(int(era_end), 12, 31, 23, 59, 59, tzinfo=timezone.utc) if is_historical_era else real_now
    history_by_id = history_by_id or {}
    history_by_fp = history_by_fp or {}
    penalized_artists = penalized_artists or {}
    ln2_over_hl = math.log(2.0) / max(1.0, float(half_life_days))

    track_weights = {}
    has_active_signal = {}
    id_to_canon = {}
    for raw_tid in track_ids:
        tid_str = str(raw_tid)
        meta = metadata.get(tid_str, {})
        if is_historical_era:
            base_w = 0.0
        else:
            base_w = 0.03
            added_dt = parse_spotify_timestamp(meta.get("added_at"))
            if added_dt is not None:
                added_days = max(0.0, (now_dt - added_dt).total_seconds() / 86400.0)
                base_w = max(0.02, 0.03 + 0.12 * math.exp(-ln2_over_hl * added_days))
        track_weights[tid_str] = base_w
        has_active_signal[tid_str] = False
        id_to_canon[tid_str] = tid_str
        for alt_id in meta.get("alt_ids") or []:
            id_to_canon.setdefault(str(alt_id), tid_str)

    # Skip live Spotify recency boosts when modeling a historical past era
    if not is_historical_era:
        tracks_section = (profile or {}).get("tracks") or {}
        for range_name, boost in (("long_term", 1.2), ("medium_term", 5.0), ("short_term", 15.0)):
            seen_in_range = set()
            for t in tracks_section.get(range_name) or []:
                if not isinstance(t, dict) or not t.get("id"):
                    continue
                canon = id_to_canon.get(str(t["id"]))
                if canon and canon not in seen_in_range:
                    seen_in_range.add(canon)
                    track_weights[canon] += boost
                    has_active_signal[canon] = True

        seen_artist_top = set()
        for t in (profile or {}).get("short_term_artists_top_tracks") or []:
            if not isinstance(t, dict) or not t.get("id"):
                continue
            canon = id_to_canon.get(str(t["id"]))
            if canon and canon not in seen_artist_top:
                seen_artist_top.add(canon)
                track_weights[canon] += 4.0
                has_active_signal[canon] = True

        recent_hits = {}
        for item in (profile or {}).get("recently_played") or []:
            if not isinstance(item, dict) or not isinstance(item.get("track"), dict):
                continue
            raw_id = item["track"].get("id")
            if not raw_id:
                continue
            canon = id_to_canon.get(str(raw_id))
            if canon:
                recent_hits[canon] = recent_hits.get(canon, 0) + 1

        for canon, hits in recent_hits.items():
            track_weights[canon] += min(hits, 5) * 12.0
            has_active_signal[canon] = True

    if history_by_id or history_by_fp:
        for raw_tid in track_ids:
            tid_str = str(raw_tid)
            meta = metadata.get(tid_str, {})
            unique_timestamps, matched_plays, matched_skips = _collect_track_history(
                tid_str, meta, history_by_id, history_by_fp
            )

            if unique_timestamps:
                decay_sum = 0.0
                for ts_str in unique_timestamps:
                    stream_dt = parse_spotify_timestamp(ts_str)
                    if stream_dt is None:
                        continue
                    if era_start is not None and stream_dt.year < int(era_start):
                        continue
                    if era_end is not None and stream_dt.year > int(era_end):
                        continue
                    delta_days = max(0.0, (now_dt - stream_dt).total_seconds() / 86400.0)
                    decay_sum += math.exp(-ln2_over_hl * delta_days)

                if decay_sum > 25.0:
                    decay_sum = 25.0 + 5.0 * math.log1p(decay_sum - 25.0)
                if decay_sum > 0.0:
                    track_weights[tid_str] += decay_sum
                    has_active_signal[tid_str] = True

            total_events = matched_plays + matched_skips
            if total_events > 0:
                skip_ratio = matched_skips / float(total_events)
                if skip_ratios_out is not None:
                    skip_ratios_out[tid_str] = round(skip_ratio, 3)
                if skip_penalty_enabled and matched_skips >= 3 and skip_ratio >= 0.60:
                    track_weights[tid_str] *= max(0.15, 1.0 - skip_ratio)

    for raw_tid in track_ids:
        tid_str = str(raw_tid)
        meta = metadata.get(tid_str, {})
        pl_list = meta.get("playlist_list")
        if isinstance(pl_list, list):
            pl_count = len(pl_list)
        else:
            pl_string = meta.get("playlists", "")
            pl_count = len([p for p in str(pl_string).split(",") if p.strip()])

        if pl_count > 1:
            if has_active_signal[tid_str]:
                track_weights[tid_str] *= 1.0 + 0.4 * min(pl_count - 1, 5)
            else:
                track_weights[tid_str] *= min(1.4, 1.0 + 0.1 * min(pl_count - 1, 4))

        track_weights[tid_str] = apply_artist_penalties(
            meta.get("artist_list") or meta.get("artists", ""),
            track_weights[tid_str],
            penalized_artists,
        )

    return [track_weights[str(tid)] for tid in track_ids]


def _reduce_for_clustering(embeddings, max_dims=20):
    """Mean-center, compress with PCA, and L2-normalize before GMM to remove CLAP cone anisotropy."""
    import numpy as np
    from sklearn.decomposition import PCA

    mat = np.nan_to_num(np.asarray(embeddings, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    n_samples, dim = mat.shape
    if n_samples >= 3:
        mat = mat - np.mean(mat, axis=0, keepdims=True)
    if dim <= max_dims or n_samples <= max_dims + 2:
        reduced = mat
    else:
        n_comp = min(int(max_dims), n_samples - 1, dim)
        pca = PCA(n_components=n_comp, random_state=42)
        reduced = pca.fit_transform(mat)

    reduced = np.nan_to_num(reduced, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(reduced, axis=1, keepdims=True)
    norms = np.where(norms > 1e-9, norms, 1.0)
    return reduced / norms


def fit_gmm_clusters(embeddings, weights, min_k=3, max_k=14, fixed_k=None, pca_dims=20, max_cluster_share=0.22):
    """Fit diagonal Gaussian Mixture Models on centered PCA vectors, split bloated clusters, and tighten bounds."""
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.mixture import GaussianMixture

    mat = np.nan_to_num(np.asarray(embeddings, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    n_samples = len(mat)
    w_arr = np.nan_to_num(np.asarray(weights, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    w_arr = np.maximum(0.0, w_arr)
    if len(w_arr) != n_samples or float(w_arr.sum()) <= 0.0:
        w_arr = np.ones(n_samples, dtype=float)

    if n_samples <= 1:
        center = mat[0].copy() if n_samples == 1 else np.zeros(mat.shape[1], dtype=float)
        c_norm = float(np.linalg.norm(center))
        if c_norm > 0:
            center = center / c_norm
        return np.zeros(n_samples, dtype=int), np.array([center]), np.ones((n_samples, 1), dtype=float), {}

    # Mean-centered full-D unit vectors prevent isotropic hubs from swallowing fringe tracks
    if n_samples >= 3:
        mat_centered = mat - np.mean(mat, axis=0, keepdims=True)
    else:
        mat_centered = mat.copy()
    c_norms = np.linalg.norm(mat_centered, axis=1, keepdims=True)
    c_norms = np.where(c_norms > 1e-9, c_norms, 1.0)
    mat_centered = mat_centered / c_norms

    x_pca = _reduce_for_clustering(mat, max_dims=pca_dims)
    k_low = max(2, min(int(min_k), n_samples - 1))
    k_high = max(k_low, min(int(max_k), n_samples - 1))

    if fixed_k is not None:
        ks_to_try = [max(1, min(int(fixed_k), n_samples - 1))]
    elif n_samples < 15:
        ks_to_try = [max(1, min(k_low, n_samples))]
    else:
        ks_to_try = list(range(k_low, k_high + 1))

    min_cluster_size = max(3, int(0.015 * n_samples)) if n_samples >= 60 else 1
    best_gmm = None
    best_bic = float("inf")
    bic_scores = {}

    for k in ks_to_try:
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            reg_covar=1e-4,
            n_init=5,
            random_state=42,
        )
        gmm.fit(x_pca)
        bic = float(gmm.bic(x_pca))
        bic_scores[k] = round(bic, 1)

        hard_labels = gmm.predict(x_pca)
        counts = np.bincount(hard_labels, minlength=k)
        non_empty = int(np.sum(counts > 0))
        smallest = int(np.min(counts)) if non_empty == k else 0

        is_degenerate = fixed_k is None and k > k_low and (non_empty < k or smallest < min_cluster_size)
        if is_degenerate:
            continue
        if bic < best_bic or best_gmm is None:
            best_bic = bic
            best_gmm = gmm

    if best_gmm is None:
        best_gmm = GaussianMixture(
            n_components=ks_to_try[0],
            covariance_type="diag",
            reg_covar=1e-4,
            n_init=5,
            random_state=42,
        ).fit(x_pca)

    probs = best_gmm.predict_proba(x_pca)
    labels = np.argmax(probs, axis=1)
    n_comp = probs.shape[1]

    # Split abnormally oversized clusters (e.g. >22% of library when k is already high)
    if fixed_k is None and n_samples >= 80 and float(max_cluster_share or 0.0) > 0.0:
        for _ in range(2):
            counts = np.bincount(labels, minlength=n_comp)
            biggest = int(np.argmax(counts))
            share_limit = max(float(max_cluster_share), 1.6 / max(1, n_comp))
            if (counts[biggest] / float(n_samples)) <= share_limit or n_comp >= k_high + 2:
                break
            mask = labels == biggest
            sub_x = x_pca[mask]
            if len(sub_x) < max(2 * min_cluster_size, 8):
                break
            sub_gmm = GaussianMixture(
                n_components=2,
                covariance_type="diag",
                reg_covar=1e-4,
                n_init=5,
                random_state=42,
            ).fit(sub_x)
            sub_probs = sub_gmm.predict_proba(sub_x)
            sub_labels = np.argmax(sub_probs, axis=1)
            if int(np.sum(sub_labels == 0)) < min_cluster_size or int(np.sum(sub_labels == 1)) < min_cluster_size:
                break

            new_cid = n_comp
            new_probs = np.zeros((n_samples, n_comp + 1), dtype=float)
            new_probs[:, :n_comp] = probs
            parent_p = probs[mask, biggest]
            new_probs[mask, biggest] = parent_p * sub_probs[:, 0]
            new_probs[mask, new_cid] = parent_p * sub_probs[:, 1]
            probs = new_probs
            labels[mask] = np.where(sub_labels == 0, biggest, new_cid)
            n_comp += 1

    c_centers = []
    for c in range(n_comp):
        soft_w = w_arr * probs[:, c]
        if float(soft_w.sum()) <= 1e-9:
            soft_w = probs[:, c]
        if float(soft_w.sum()) <= 1e-9:
            c_vec = np.mean(mat_centered, axis=0)
        else:
            c_vec = np.average(mat_centered, axis=0, weights=soft_w)
        c_norm = float(np.linalg.norm(c_vec))
        if c_norm > 0:
            c_vec = c_vec / c_norm
        c_centers.append(c_vec)
    c_centers_mat = np.vstack(c_centers)

    # Tighten cluster bounds in mean-centered full-D cosine space and keep soft probs consistent
    sims = cosine_similarity(mat_centered, c_centers_mat)
    for i in range(len(labels)):
        best_c = int(np.argmax(sims[i]))
        if sims[i, best_c] > sims[i, labels[i]] + 0.03:
            labels[i] = best_c
            shifted = (sims[i] - float(np.max(sims[i]))) * 6.0
            exps = np.exp(shifted)
            denom = float(exps.sum())
            if denom > 1e-9:
                probs[i] = exps / denom

    final_centers = []
    for c in range(n_comp):
        mask = labels == c
        if np.any(mask):
            cw = w_arr[mask]
            c_vec = np.average(mat[mask], axis=0, weights=cw) if float(cw.sum()) > 1e-9 else np.mean(mat[mask], axis=0)
        else:
            pw = w_arr * probs[:, c]
            c_vec = np.average(mat, axis=0, weights=pw) if float(pw.sum()) > 1e-9 else np.mean(mat, axis=0)
        c_norm = float(np.linalg.norm(c_vec))
        if c_norm > 0:
            c_vec = c_vec / c_norm
        final_centers.append(c_vec)

    return labels, np.vstack(final_centers), probs, bic_scores


def fit_hdbscan_clusters(embeddings, weights, umap_dims=10, min_cluster_ratio=0.024, max_cluster_share=0.22):
    """Density-based clustering in cosine-UMAP manifold via HDBSCAN, allowing -1 unclustered outliers."""
    import numpy as np
    from sklearn.mixture import GaussianMixture

    mat = np.nan_to_num(np.asarray(embeddings, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    n_samples = len(mat)
    w_arr = np.nan_to_num(np.asarray(weights, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    w_arr = np.maximum(0.0, w_arr)
    if len(w_arr) != n_samples or float(w_arr.sum()) <= 0.0:
        w_arr = np.ones(n_samples, dtype=float)

    try:
        from sklearn.cluster import HDBSCAN
    except ImportError:
        return fit_gmm_clusters(mat, w_arr, min_k=3, max_k=14, max_cluster_share=max_cluster_share)

    if n_samples < 30:
        return fit_gmm_clusters(mat, w_arr, min_k=2, max_k=min(6, max(2, n_samples - 1)), max_cluster_share=max_cluster_share)

    mat_centered = mat - np.mean(mat, axis=0, keepdims=True)
    c_norms = np.linalg.norm(mat_centered, axis=1, keepdims=True)
    c_norms = np.where(c_norms > 1e-9, c_norms, 1.0)
    mat_centered = mat_centered / c_norms

    raw_min = int(float(min_cluster_ratio) * n_samples)
    min_c_size = max(12, raw_min) if n_samples >= 120 else max(5, min(12, n_samples // 6))
    min_samples = max(4, min_c_size // 3)

    n_comp = max(2, min(int(umap_dims), n_samples - 2, mat.shape[1]))
    try:
        import umap

        reducer = umap.UMAP(
            n_components=n_comp,
            n_neighbors=min(15, max(5, min_c_size)),
            min_dist=0.0,
            metric="cosine",
            random_state=42,
        )
        x_embed = reducer.fit_transform(mat_centered)
    except Exception:
        x_embed = _reduce_for_clustering(mat, max_dims=n_comp)

    hdb = HDBSCAN(
        min_cluster_size=min_c_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="leaf",
        copy=True,
    )
    hdb.fit(x_embed)
    raw_labels = hdb.labels_.astype(int)
    raw_probs = getattr(hdb, "probabilities_", np.where(raw_labels >= 0, 1.0, 0.0))

    found_ids = sorted(c for c in set(raw_labels.tolist()) if c >= 0)
    if len(found_ids) < 2:
        return fit_gmm_clusters(mat, w_arr, min_k=3, max_k=14, max_cluster_share=max_cluster_share)

    # Split any oversized dense continent cleanly while preserving density outliers (-1)
    if n_samples >= 80 and float(max_cluster_share or 0.0) > 0.0:
        min_half = max(4, min_c_size // 2)
        for _ in range(2):
            cur_ids = sorted(c for c in set(raw_labels.tolist()) if c >= 0)
            share_limit = max(float(max_cluster_share), 1.6 / max(1, len(cur_ids)))
            biggest = max(cur_ids, key=lambda cid: int(np.sum(raw_labels == cid)))
            big_mask = raw_labels == biggest
            if (int(np.sum(big_mask)) / float(n_samples)) <= share_limit or len(cur_ids) >= 18:
                break
            sub_x = x_embed[big_mask]
            if len(sub_x) < max(2 * min_half, 8):
                break
            sub_gmm = GaussianMixture(
                n_components=2, covariance_type="diag", reg_covar=1e-4, n_init=5, random_state=42
            ).fit(sub_x)
            sub_p = sub_gmm.predict_proba(sub_x)
            sub_lbls = np.argmax(sub_p, axis=1)
            if int(np.sum(sub_lbls == 0)) < min_half or int(np.sum(sub_lbls == 1)) < min_half:
                break
            new_cid = max(cur_ids) + 1
            raw_labels[big_mask] = np.where(sub_lbls == 0, biggest, new_cid)
            raw_probs[big_mask] = np.max(sub_p, axis=1)

    final_ids = sorted(c for c in set(raw_labels.tolist()) if c >= 0)
    id_map = {old_cid: new_idx for new_idx, old_cid in enumerate(final_ids)}
    labels = np.array([id_map[c] if c >= 0 else -1 for c in raw_labels], dtype=int)
    n_out = len(final_ids)

    # Reject orthogonal border tracks dragged into clusters by UMAP k-NN edges
    c_centers = []
    for cid in range(n_out):
        mask = labels == cid
        cw = w_arr[mask]
        cv = np.average(mat_centered[mask], axis=0, weights=cw) if float(cw.sum()) > 1e-9 else np.mean(mat_centered[mask], axis=0)
        cn = float(np.linalg.norm(cv))
        c_centers.append(cv / cn if cn > 0 else cv)
    c_centers_mat = np.vstack(c_centers)

    for i in range(n_samples):
        if labels[i] >= 0 and float(np.dot(mat_centered[i], c_centers_mat[labels[i]])) < 0.20:
            labels[i] = -1

    kept_cids = sorted(c for c in set(labels.tolist()) if c >= 0 and int(np.sum(labels == c)) > 0)
    if len(kept_cids) < 2:
        return fit_gmm_clusters(mat, w_arr, min_k=3, max_k=14, max_cluster_share=max_cluster_share)

    re_map = {old_c: new_c for new_c, old_c in enumerate(kept_cids)}
    labels = np.array([re_map[c] if c in re_map else -1 for c in labels], dtype=int)
    n_out = len(kept_cids)

    centers = []
    probs = np.zeros((n_samples, n_out), dtype=float)
    for new_cid in range(n_out):
        mask = labels == new_cid
        cw = w_arr[mask]
        c_vec = np.average(mat[mask], axis=0, weights=cw) if float(cw.sum()) > 1e-9 else np.mean(mat[mask], axis=0)
        c_norm = float(np.linalg.norm(c_vec))
        if c_norm > 0:
            c_vec = c_vec / c_norm
        centers.append(c_vec)

    for i in range(n_samples):
        if labels[i] >= 0:
            probs[i, labels[i]] = float(raw_probs[i]) if i < len(raw_probs) else 1.0

    return labels, np.vstack(centers), probs, {}


def _format_macro_title(macro_name):
    """Format a canonical macro-genre key into a clean display title."""
    special = {
        "dance pop": "Dance-Pop & Synthpop",
        "traditional pop": "Traditional Pop & Standards",
        "alternative / indie": "Alternative & Indie",
        "r&b": "R&B",
        "soul / funk": "Soul & Funk",
        "electronic / edm": "Electronic & EDM",
        "ambient / lo-fi": "Ambient & Lo-Fi",
        "soundtrack": "Soundtrack & OST",
        "folk / singer-songwriter": "Folk & Singer-Songwriter",
        "latin": "Latin & Reggaeton",
        "reggae / caribbean": "Reggae & Caribbean",
        "k-pop": "K-Pop",
        "j-pop / city pop": "J-Pop & City Pop",
        "afrobeats / african": "Afrobeats & African",
        "indian / bollywood": "Indian & Bollywood",
        "world / traditional": "World & Traditional",
        "comedy / novelty": "Comedy & Novelty",
    }
    low = str(macro_name or "").strip().lower()
    return special.get(low, low.title() if low else "Music")


def fit_hierarchical_macro_clusters(
    embeddings,
    weights,
    track_ids,
    metadata,
    min_macro_ratio=0.02,
    attach_threshold=0.30,
    refine_margin=0.10,
    cohesion_floor=0.18,
):
    """
    Hybrid Level-1 macro-genre clustering:
    1. Keep universal macro-genres with >= max(18, min_macro_ratio * N) tracks.
    2. Fold rare/missing-macro tracks into nearest macro centroid in centered 512-D CLAP space (>= attach_threshold).
    3. Run 1 light centroid refinement pass (move only if another macro beats current by >= refine_margin).
    Falls back to GMM if fewer than 2 macro-genres qualify.
    """
    import numpy as np

    mat = np.nan_to_num(np.asarray(embeddings, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    n_samples = len(mat)
    w_arr = np.nan_to_num(np.asarray(weights, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    w_arr = np.maximum(0.0, w_arr)
    if len(w_arr) != n_samples or float(w_arr.sum()) <= 0.0:
        w_arr = np.ones(n_samples, dtype=float)

    if n_samples < 30:
        lbls, ctrs, prbs, _ = fit_gmm_clusters(mat, w_arr, min_k=2, max_k=min(6, max(2, n_samples - 1)))
        return lbls, ctrs, prbs, {}

    try:
        from clap_embedder import map_tags_to_macro_genres
    except Exception:
        map_tags_to_macro_genres = lambda _t: []

    raw_macros = []
    macro_counts = {}
    for tid in track_ids:
        info = metadata.get(str(tid), {})
        m = str(info.get("macro_genre") or "").strip().lower()
        g_low = str(info.get("genres") or "").lower()
        if not m and g_low:
            mapped = map_tags_to_macro_genres(g_low)
            m = mapped[0] if mapped else ""
        raw_macros.append(m)
        if m:
            macro_counts[m] = macro_counts.get(m, 0) + 1

    min_macro_size = max(18, int(float(min_macro_ratio) * n_samples)) if n_samples >= 120 else max(6, n_samples // 10)
    kept_macros = [m for m, cnt in sorted(macro_counts.items(), key=lambda x: -x[1]) if cnt >= min_macro_size]
    if len(kept_macros) < 2:
        lbls, ctrs, prbs, _ = fit_gmm_clusters(mat, w_arr, min_k=3, max_k=8)
        return lbls, ctrs, prbs, {}

    mat_c = mat - np.mean(mat, axis=0, keepdims=True)
    norms = np.linalg.norm(mat_c, axis=1, keepdims=True)
    mat_c = mat_c / np.where(norms > 1e-9, norms, 1.0)

    # Unweighted centroids prevent high-recency artists from warping a genre's acoustic center
    def _compute_centered_centroids(assign_arr, k_count):
        ctrs = []
        for c in range(k_count):
            mask = assign_arr == c
            if not np.any(mask):
                ctrs.append(np.zeros(mat_c.shape[1], dtype=float))
                continue
            cv = np.mean(mat_c[mask], axis=0)
            cn = float(np.linalg.norm(cv))
            ctrs.append(cv / cn if cn > 0 else cv)
        return np.vstack(ctrs)

    macro_to_id = {m: idx for idx, m in enumerate(kept_macros)}
    # Editorial/lyrical categories like Comedy & Novelty span every musical style;
    # never let their acoustic centroid attract non-comedy tracks during folding or refinement.
    editorial_only_ids = {idx for idx, m in enumerate(kept_macros) if m in ("comedy / novelty",)}
    init_labels = np.array([macro_to_id.get(m, -1) for m in raw_macros], dtype=int)
    c_mat = _compute_centered_centroids(init_labels, len(kept_macros))

    def _masked_sims(sim_matrix):
        if not editorial_only_ids or len(editorial_only_ids) >= sim_matrix.shape[1]:
            return sim_matrix
        out = sim_matrix.copy()
        for eid in editorial_only_ids:
            out[:, eid] = -2.0
        return out

    # Fold rare/missing-macro tracks into nearest acoustic macro centroid
    sims = _masked_sims(mat_c @ c_mat.T)
    labels = init_labels.copy()
    for i in range(n_samples):
        if labels[i] < 0:
            best_j = int(np.argmax(sims[i]))
            if float(sims[i, best_j]) >= float(attach_threshold):
                labels[i] = best_j

    # 2-pass light centroid refinement:
    # - Tracks with a verified kept macro_genre stay in their macro unless genuinely mislabeled
    #   (weak similarity < 0.25 to own macro AND another macro beats it by >= +0.22).
    # - Rare/untagged tracks folded in acoustically refine freely with refine_margin.
    has_verified_macro = init_labels >= 0
    for _ in range(2):
        c_mat2 = _compute_centered_centroids(labels, len(kept_macros))
        raw_sims2 = mat_c @ c_mat2.T
        sims2 = _masked_sims(raw_sims2)
        changed = 0
        for i in range(n_samples):
            if labels[i] >= 0:
                if labels[i] in editorial_only_ids:
                    continue
                best_j = int(np.argmax(sims2[i]))
                cur_s = float(raw_sims2[i, labels[i]])
                best_s = float(sims2[i, best_j])
                if has_verified_macro[i]:
                    if best_j != labels[i] and cur_s < 0.25 and best_s >= cur_s + 0.22:
                        labels[i] = best_j
                        changed += 1
                    elif cur_s < 0.12:
                        labels[i] = -1
                        changed += 1
                else:
                    if best_j != labels[i] and best_s >= cur_s + float(refine_margin):
                        labels[i] = best_j
                        changed += 1
                    elif cur_s < float(cohesion_floor):
                        labels[i] = -1
                        changed += 1
        if changed == 0:
            break

    # Compact surviving clusters
    kept_cids = sorted(c for c in range(len(kept_macros)) if int(np.sum(labels == c)) > 0)
    if len(kept_cids) < 2:
        lbls, ctrs, prbs, _ = fit_gmm_clusters(mat, w_arr, min_k=3, max_k=8)
        return lbls, ctrs, prbs, {}

    remap = {old_c: new_c for new_c, old_c in enumerate(kept_cids)}
    labels = np.array([remap[c] if c in remap else -1 for c in labels], dtype=int)
    macro_names = {}
    for old_c in kept_cids:
        new_c = remap[old_c]
        raw_m = kept_macros[old_c]
        title = _format_macro_title(raw_m)
        if raw_m == "jazz":
            c_idx = np.where(labels == new_c)[0]
            trad_cnt = sum(1 for i in c_idx if "traditional pop" in str(metadata.get(str(track_ids[i]), {}).get("genres") or "").lower())
            if trad_cnt >= max(8, int(0.20 * len(c_idx))):
                title = "Jazz & Standards"
        elif raw_m == "soundtrack":
            c_idx = np.where(labels == new_c)[0]
            cls_cnt = sum(1 for i in c_idx if "classical" in str(metadata.get(str(track_ids[i]), {}).get("genres") or "").lower())
            if cls_cnt >= max(8, int(0.15 * len(c_idx))):
                title = "Classical & Soundtrack"
        macro_names[new_c] = title
    n_out = len(kept_cids)

    final_c_mat = _compute_centered_centroids(labels, n_out)
    final_sims = mat_c @ final_c_mat.T
    centers = []
    probs = np.zeros((n_samples, n_out), dtype=float)
    for cid in range(n_out):
        mask = labels == cid
        cw = w_arr[mask]
        c_vec = np.average(mat[mask], axis=0, weights=cw) if float(cw.sum()) > 1e-9 else np.mean(mat[mask], axis=0)
        cn = float(np.linalg.norm(c_vec))
        centers.append(c_vec / cn if cn > 0 else c_vec)

    for i in range(n_samples):
        if labels[i] >= 0:
            probs[i, labels[i]] = float(np.clip(final_sims[i, labels[i]], 0.05, 1.0))

    return labels, np.vstack(centers), probs, macro_names


def _build_subvibe_label(sid, top_genres, telemetry, parent_macro_label, used_names):
    """Build a clean genre/acoustic sub-vibe title without obscure '(Artist Style)' suffixes."""
    clean_genres = []
    seen_g = set()
    for g in top_genres or []:
        g_clean = str(g or "").strip()
        if g_clean and g_clean.lower() not in seen_g:
            seen_g.add(g_clean.lower())
            clean_genres.append(g_clean)

    t = telemetry or {}
    energy = t.get("avg_energy")
    valence = t.get("avg_valence")
    acoustic = t.get("avg_acousticness")
    mood = ""
    if isinstance(acoustic, (int, float)) and acoustic >= 0.65:
        mood = "Acoustic"
    elif isinstance(energy, (int, float)) and energy >= 0.85:
        mood = "High-Energy"
    elif isinstance(energy, (int, float)) and energy <= 0.58:
        mood = "Mellow"
    elif isinstance(valence, (int, float)) and valence >= 0.55:
        mood = "Upbeat"
    elif isinstance(valence, (int, float)) and valence <= 0.40:
        mood = "Moody"

    if len(clean_genres) >= 2:
        title = f"{clean_genres[0]} & {clean_genres[1]}"
    elif len(clean_genres) == 1:
        title = f"{mood} {clean_genres[0]}".strip() if mood else clean_genres[0]
    else:
        title = f"{mood} {parent_macro_label}".strip() if mood else f"{parent_macro_label} Pocket {sid + 1}"

    if title.lower() in used_names:
        if mood and mood.lower() not in title.lower():
            title = f"{mood} {clean_genres[0]}" if clean_genres else f"{mood} {parent_macro_label}"
    base = title
    suffix = 2
    while title.lower() in used_names:
        title = f"{base} #{suffix}"
        suffix += 1
    used_names.add(title.lower())
    return title


def fit_subclusters_for_macro(
    cluster_idx,
    kept_embeddings,
    weights,
    kept_track_ids,
    metadata,
    parent_macro_label,
    total_weight_sum,
    global_genre_counts,
):
    """Discover 2-4 clean acoustic sub-vibes inside a Level-1 macro cluster for interactive drill-down."""
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.metrics.pairwise import cosine_similarity

    n_sub = len(cluster_idx)
    if n_sub < 24:
        return [], {}

    sub_emb = kept_embeddings[cluster_idx]
    sub_c = sub_emb - np.mean(sub_emb, axis=0, keepdims=True)
    norms = np.linalg.norm(sub_c, axis=1, keepdims=True)
    sub_c = sub_c / np.where(norms > 1e-9, norms, 1.0)

    max_sk = min(4, max(2, n_sub // 18))
    min_sub_size = max(8, int(0.12 * n_sub))
    best_km = None
    best_score = -2.0
    for sk in range(2, max_sk + 1):
        km = KMeans(n_clusters=sk, random_state=42, n_init=10).fit(sub_c)
        counts = np.bincount(km.labels_, minlength=sk)
        if int(np.min(counts)) < min_sub_size:
            continue
        score = float(silhouette_score(sub_c, km.labels_, metric="cosine"))
        if score > best_score:
            best_score = score
            best_km = km

    if best_km is None or best_score < 0.08:
        return [], {}

    sub_labels = best_km.labels_
    n_k = int(best_km.n_clusters)
    parent_low = str(parent_macro_label or "").strip().lower()
    parent_tokens = {w for w in parent_low.replace("&", " ").replace("/", " ").split() if len(w) > 2}

    # Compute parent-local genre counts so sub-vibe TF-IDF highlights what DISTINGUISHES sibling sub-vibes
    parent_genre_counts = {}
    for gp in cluster_idx:
        tid = kept_track_ids[gp]
        for g in {x.strip().lower() for x in str(metadata.get(tid, {}).get("genres") or "").split(",") if x.strip()}:
            parent_genre_counts[g] = parent_genre_counts.get(g, 0) + 1

    subclusters_out = []
    tid_to_sub_id = {}
    used_sub_names = set()

    for sid in range(n_k):
        local_pos = np.where(sub_labels == sid)[0]
        if len(local_pos) == 0:
            continue
        global_pos = cluster_idx[local_pos]
        for gp in global_pos:
            tid_to_sub_id[kept_track_ids[gp]] = sid

        sw = weights[global_pos]
        s_center = np.average(kept_embeddings[global_pos], axis=0, weights=sw) if float(sw.sum()) > 1e-9 else np.mean(kept_embeddings[global_pos], axis=0)
        sn = float(np.linalg.norm(s_center))
        if sn > 0:
            s_center = s_center / sn

        genre_freq = {}
        for gp in global_pos:
            tid = kept_track_ids[gp]
            for g in {x.strip().lower() for x in str(metadata.get(tid, {}).get("genres") or "").split(",") if x.strip()}:
                if g == parent_low or (parent_tokens and g in parent_tokens):
                    continue
                genre_freq[g] = genre_freq.get(g, 0.0) + 1.0
        tfidf = {
            g: (freq / max(1.0, float(len(global_pos))))
            * (0.35 + max(0.0, math.log((n_sub + 1.0) / (parent_genre_counts.get(g, 1) + 1.0))))
            for g, freq in genre_freq.items()
        }
        top_g = [g.title() for g, _ in sorted(tfidf.items(), key=lambda x: x[1], reverse=True)[:3]]

        sims = cosine_similarity([s_center], kept_embeddings[global_pos])[0]
        log_sw = np.log1p(np.maximum(0.0, sw))
        log_sw_max = float(np.max(log_sw)) if len(log_sw) else 0.0
        w_factor = (0.55 + 0.45 * (log_sw / log_sw_max)) if log_sw_max > 1e-9 else np.ones_like(sims)
        anchor_scores = sims * w_factor
        top_local = np.argsort(anchor_scores)[::-1][:5]
        anchors = [
            {
                "name": metadata.get(kept_track_ids[global_pos[li]], {}).get("name", "Unknown"),
                "artist": metadata.get(kept_track_ids[global_pos[li]], {}).get("artists", "Unknown"),
                "similarity": round(float(sims[li]), 3),
            }
            for li in top_local
        ]

        telemetry = _compute_cluster_telemetry(global_pos, kept_track_ids, metadata)
        sub_title = _build_subvibe_label(sid, top_g, telemetry, parent_macro_label, used_sub_names)
        subclusters_out.append(
            {
                "sub_cluster_id": sid,
                "vibe_label": sub_title,
                "top_genres": top_g,
                "track_count": int(len(global_pos)),
                "raw_percentage": round((len(global_pos) / float(n_sub)) * 100.0, 1),
                "weighted_share_pct": round((float(sw.sum()) / max(1e-9, total_weight_sum)) * 100.0, 1),
                "anchor_tracks": anchors,
                "telemetry": telemetry,
            }
        )

    return subclusters_out, tid_to_sub_id


def build_vibe_label(cluster_id, top_genre_names, anchor_tracks, cluster_size, used_labels, used_artists):
    """Construct a human-readable, guaranteed-unique vibe title for a cluster."""
    artist_counts = {}
    for tr in anchor_tracks or []:
        primary = _extract_primary_artist(tr.get("artist") or "")
        if primary and primary.lower() != "unknown":
            artist_counts[primary] = artist_counts.get(primary, 0) + 1

    top_artist = sorted(artist_counts.items(), key=lambda x: x[1], reverse=True)[0][0] if artist_counts else ""
    second_artist = ""
    for tr in anchor_tracks or []:
        primary = _extract_primary_artist(tr.get("artist") or "")
        if primary and primary.lower() != "unknown" and primary.lower() != top_artist.lower():
            second_artist = primary
            break

    if top_genre_names and top_artist:
        vibe_title = f"{', '.join(top_genre_names[:2])} ({top_artist} Style)"
    elif top_artist:
        vibe_title = f"{top_artist} Sound"
    elif top_genre_names:
        vibe_title = f"{', '.join(top_genre_names[:2])}"
    else:
        vibe_title = f"Vibe Cluster {cluster_id}"

    artist_already_used = bool(top_artist) and (top_artist.lower() in used_artists)
    if vibe_title in used_labels or artist_already_used:
        if top_artist:
            if cluster_size > 500:
                candidate = f"Historical {top_artist} Archive"
            elif second_artist:
                candidate = f"Active {top_artist} & {second_artist} Rotation"
            else:
                candidate = f"Active {top_artist} Mix"
            if candidate in used_labels and top_genre_names:
                candidate = f"{candidate} ({top_genre_names[0]})"
            vibe_title = candidate

    base_title = vibe_title
    suffix = 2
    while vibe_title in used_labels:
        vibe_title = f"{base_title} #{suffix}"
        suffix += 1

    used_labels.add(vibe_title)
    if top_artist:
        used_artists.add(top_artist.lower())
    return vibe_title


def name_clusters_with_ollama(clusters_out, prefs=None, custom_labels=None, timeout=25):
    """Batch-name discovered music clusters in one Ollama /api/chat call when configured."""
    import requests

    if not clusters_out:
        return False

    eff_prefs = prefs or get_effective_preferences()
    if str(eff_prefs.get("llm_backend") or "").strip().lower() != "ollama":
        return False

    base_url = _sanitize_llm_url(
        eff_prefs.get("ollama_url"),
        default=getattr(config, "DEFAULT_OLLAMA_URL", "http://127.0.0.1:11434"),
    )
    model = str(eff_prefs.get("ollama_model") or getattr(config, "DEFAULT_OLLAMA_MODEL", "qwen3:8b")).strip()
    if not model:
        return False

    cluster_briefs = []
    for c in clusters_out:
        anchors = [f"{a.get('name', '')} - {a.get('artist', '').split(',')[0].strip()}" for a in (c.get("anchor_tracks") or [])[:5]]
        t = c.get("telemetry") or {}
        cluster_briefs.append(
            {
                "id": str(c["cluster_id"]),
                "tracks": c.get("track_count", 0),
                "top_tags": c.get("top_genres") or [],
                "avg_bpm": t.get("avg_bpm"),
                "avg_energy": t.get("avg_energy"),
                "avg_valence": t.get("avg_valence"),
                "sample_songs": anchors,
            }
        )

    sys_prompt = (
        "You name music taste clusters from anchor songs and acoustic metrics. "
        "Return ONLY a JSON object mapping each cluster id string to a concise, natural 2-4 word musical genre or mood title "
        "(e.g. 'Orchestral & Film Scores', 'Vintage Vocal Jazz', '70s Classic Rock', 'Modern Pop & R&B'). "
        "Rules: no emojis, no 'Style' or 'Sound' suffixes, no artist-only names unless all samples are covers/comedy, "
        "and make every cluster name distinct."
    )
    user_prompt = json.dumps({"clusters": cluster_briefs}, ensure_ascii=False)

    try:
        resp = requests.post(
            f"{base_url}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "think": False,
                "format": "json",
                "options": {"temperature": 0.2, "num_predict": 400},
            },
            timeout=timeout,
            allow_redirects=False,
        )
        if resp.status_code != 200:
            return False
        content = ((resp.json().get("message") or {}).get("content") or "").strip()
        if not content:
            return False
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            return False
    except Exception as e:
        print(f"      ⚠️ Ollama cluster naming skipped ({e}); keeping heuristic titles.")
        return False

    custom_map = custom_labels or {}
    used_names = set()
    updated = 0
    for c in clusters_out:
        cid_str = str(c["cluster_id"])
        raw_name = parsed.get(cid_str)
        if not isinstance(raw_name, str):
            continue
        clean = " ".join(raw_name.strip().split())[:45]
        if not clean:
            continue
        cand = clean
        n_idx = 2
        while cand.lower() in used_names:
            cand = f"{clean} ({n_idx})"
            n_idx += 1
        used_names.add(cand.lower())
        c["auto_vibe_label"] = cand
        c["vibe_label"] = custom_map.get(cid_str) or cand
        updated += 1

    return updated > 0


def _compute_cluster_telemetry(cluster_idx, track_ids, metadata):
    bpms, energies, valences, dances, acoustics = [], [], [], [], []
    real_count = 0
    for idx in cluster_idx:
        tid = str(track_ids[idx])
        af = metadata.get(tid, {}).get("audio_features")
        if is_real_audio_features(af):
            real_count += 1
            if isinstance(af.get("bpm"), (int, float)):
                bpms.append(float(af["bpm"]))
            if isinstance(af.get("energy"), (int, float)):
                energies.append(float(af["energy"]))
            if isinstance(af.get("valence"), (int, float)):
                valences.append(float(af["valence"]))
            if isinstance(af.get("danceability"), (int, float)):
                dances.append(float(af["danceability"]))
            if isinstance(af.get("acousticness"), (int, float)):
                acoustics.append(float(af["acousticness"]))

    total = max(1, len(cluster_idx))
    return {
        "avg_bpm": round(sum(bpms) / len(bpms), 1) if bpms else None,
        "avg_energy": round(sum(energies) / len(energies), 2) if energies else None,
        "avg_valence": round(sum(valences) / len(valences), 2) if valences else None,
        "avg_danceability": round(sum(dances) / len(dances), 2) if dances else None,
        "avg_acousticness": round(sum(acoustics) / len(acoustics), 2) if acoustics else None,
        "telemetry_coverage_pct": round((real_count / total) * 100.0, 1),
    }


def compute_yearly_centroids(track_ids, embeddings, metadata, history_by_id=None, history_by_fp=None):
    """Compute play-weighted unit-normalized vector centroids per calendar year for era trajectory."""
    import numpy as np

    if len(track_ids) == 0 or len(embeddings) == 0 or (not history_by_id and not history_by_fp):
        return []

    history_by_id = history_by_id or {}
    history_by_fp = history_by_fp or {}
    dim = embeddings.shape[1]
    year_sums = {}
    year_plays = {}
    year_tracks = {}

    for idx, raw_tid in enumerate(track_ids):
        tid = str(raw_tid)
        meta = metadata.get(tid, {})
        timestamps, _, _ = _collect_track_history(tid, meta, history_by_id, history_by_fp)
        if not timestamps:
            continue

        yr_counts = {}
        for ts in timestamps:
            dt = parse_spotify_timestamp(ts)
            if dt is not None:
                yr_counts[dt.year] = yr_counts.get(dt.year, 0) + 1

        vec = embeddings[idx]
        for yr, cnt in yr_counts.items():
            if yr not in year_sums:
                year_sums[yr] = np.zeros(dim, dtype=float)
                year_plays[yr] = 0
                year_tracks[yr] = set()
            year_sums[yr] += vec * float(cnt)
            year_plays[yr] += cnt
            year_tracks[yr].add(tid)

    out = []
    for yr in sorted(year_sums):
        v = year_sums[yr]
        norm = float(np.linalg.norm(v))
        if norm > 0:
            v = v / norm
        out.append(
            {
                "year": int(yr),
                "plays": int(year_plays[yr]),
                "unique_tracks": len(year_tracks[yr]),
                "centroid_vector": v.tolist(),
            }
        )
    return out


def _filter_by_era(kept_indices, track_ids, metadata, history_by_id, history_by_fp, era_start, era_end):
    if era_start is None and era_end is None:
        return kept_indices, set()
    lo = int(era_start) if era_start is not None else 1900
    hi = int(era_end) if era_end is not None else 2100

    era_kept = []
    era_excluded = set()
    for idx in kept_indices:
        tid = str(track_ids[idx])
        meta = metadata.get(tid, {})
        timestamps, _, _ = _collect_track_history(tid, meta, history_by_id, history_by_fp)

        in_era = False
        if timestamps:
            for ts in timestamps:
                dt = parse_spotify_timestamp(ts)
                if dt is not None and lo <= dt.year <= hi:
                    in_era = True
                    break
        else:
            yr_str = str(meta.get("year") or "")[:4]
            if yr_str.isdigit() and lo <= int(yr_str) <= hi:
                in_era = True

        if in_era:
            era_kept.append(idx)
        else:
            era_excluded.add(tid)
    return era_kept, era_excluded


def main():
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Music Taste Analyzer - Stage 2 Taste Clusterer")
    parser.add_argument("--avoid-artists", type=str, default=None, help="Comma-separated artists to exclude from taste modeling")
    parser.add_argument("--avoid-genres", type=str, default=None, help="Comma-separated genres to exclude from taste modeling")
    parser.add_argument("--half-life", type=float, default=None, help="Time-decay half-life in days")
    parser.add_argument("--no-skip-penalty", action="store_true", help="Disable skip-rate negative weighting")
    parser.add_argument("--era-start", type=int, default=None, help="Optional start year (YYYY) for era taste modeling")
    parser.add_argument("--era-end", type=int, default=None, help="Optional end year (YYYY) for era taste modeling")
    parser.add_argument(
        "--provider",
        choices=["spotify", "ytmusic", "unified"],
        default=None,
        help="Music provider profile to load (default: active preference)",
    )
    parser.add_argument(
        "--method",
        choices=["auto", "hierarchical", "hdbscan", "gmm"],
        default="auto",
        help="Clustering algorithm: hierarchical (macro-genres + sub-vibes), hdbscan, or gmm (default: auto)",
    )
    parser.add_argument("--k", type=int, default=None, help="Optional fixed number of clusters")
    parser.add_argument("--no-llm-names", action="store_true", help="Skip batched Ollama cluster naming")
    args = parser.parse_args()

    if args.era_start is not None and args.era_end is not None and args.era_start > args.era_end:
        print(f"❌ Error: --era-start ({args.era_start}) cannot exceed --era-end ({args.era_end}).")
        sys.exit(1)

    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity

    prefs = get_effective_preferences()
    avoid_artists = (
        normalize_avoid_list(args.avoid_artists) if args.avoid_artists is not None else prefs["avoid_artists"]
    )
    avoid_genres = (
        normalize_avoid_list(args.avoid_genres) if args.avoid_genres is not None else prefs["avoid_genres"]
    )
    half_life_days = float(args.half_life) if args.half_life is not None else float(prefs["half_life_days"])
    skip_penalty_enabled = False if args.no_skip_penalty else bool(prefs["skip_penalty_enabled"])
    custom_labels = prefs.get("cluster_labels") or {}

    print("==================================================")
    print(" Taste Clustering Engine - Stage 2")
    print("==================================================")

    print("[1/3] Loading Vector Matrix...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    npz_path = os.path.join(base_dir, "taste_vectors.npz")
    meta_path = os.path.join(base_dir, "track_metadata.json")

    if not os.path.exists(npz_path) or not os.path.exists(meta_path):
        print("❌ Error: Missing vector or metadata files. Run npu_vectorizer.py first.")
        sys.exit(1)

    with np.load(npz_path) as data:
        embeddings = np.nan_to_num(np.array(data["embeddings"], dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        track_ids = [str(tid) for tid in data["track_ids"]]
        embed_backend = (
            str(data["embed_backend"].item() if hasattr(data["embed_backend"], "item") else data["embed_backend"])
            if "embed_backend" in data
            else ("clap" if embeddings.ndim == 2 and embeddings.shape[1] == 512 else "minilm")
        )

    metadata = load_json_safe(meta_path)
    if not isinstance(metadata, dict) or len(embeddings) == 0 or len(embeddings) != len(track_ids):
        print("❌ Error: Vector matrix or metadata is empty or mismatched.")
        sys.exit(1)

    # Clear stale sub_cluster_id across all metadata entries before reclustering
    for info in metadata.values():
        if isinstance(info, dict):
            info.pop("sub_cluster_id", None)

    print(f"      ✅ Loaded {embeddings.shape[0]} tracks of {embeddings.shape[1]}-dimensions.")

    eff_provider = args.provider or prefs.get("active_provider", "spotify")
    profile = (
        load_merged_music_profile(
            stage1_dir=os.path.join(ROOT_DIR, "01_Data_Extractor"),
            provider=eff_provider,
        )
        or {}
    )
    history_by_id, history_by_fp = load_extended_history(profile)

    kept_indices, excluded_ids = filter_excluded_tracks(
        track_ids,
        metadata,
        avoid_artists=avoid_artists,
        avoid_genres=avoid_genres,
    )
    if excluded_ids:
        print(
            f"      🚫 Session Taste Exclusions active: excluded {len(excluded_ids)} tracks "
            f"(Artists: {avoid_artists or 'None'} | Genres: {avoid_genres or 'None'})"
        )
    if not kept_indices:
        print("      ⚠️ Exclusions matched every track; keeping full library for clustering.")
        kept_indices = list(range(len(track_ids)))
        excluded_ids = set()

    if args.era_start is not None or args.era_end is not None:
        era_kept, era_excl = _filter_by_era(
            kept_indices, track_ids, metadata, history_by_id, history_by_fp, args.era_start, args.era_end
        )
        if era_kept:
            kept_indices = era_kept
            excluded_ids |= era_excl
            print(f"      🕰️ Era Filter ({args.era_start or 'start'}–{args.era_end or 'now'}): {len(kept_indices)} matching tracks.")
        else:
            print("      ⚠️ Era filter matched 0 tracks; keeping full non-excluded library.")

    kept_track_ids = [track_ids[i] for i in kept_indices]
    kept_embeddings = embeddings[kept_indices]

    print("\n[2/3] Calculating Recency Bias & Skip-Adjusted Weights...")
    penalized_artists = load_penalized_artists()
    skip_ratios = {}

    weights_list = compute_recency_weights(
        kept_track_ids,
        metadata,
        profile,
        history_by_id=history_by_id,
        history_by_fp=history_by_fp,
        penalized_artists=penalized_artists,
        half_life_days=half_life_days,
        skip_penalty_enabled=skip_penalty_enabled,
        skip_ratios_out=skip_ratios,
        era_start=args.era_start,
        era_end=args.era_end,
    )
    weights = np.array(weights_list, dtype=float)
    total_weight_sum = float(weights.sum())
    if total_weight_sum <= 0.0:
        weights = np.ones(len(kept_track_ids), dtype=float)
        total_weight_sum = float(weights.sum())

    print(
        f"      ✅ Applied recency bias (Half-life: {half_life_days:.0f}d | Max weight: {weights.max():.2f} | "
        f"Skip penalty: {'ON' if skip_penalty_enabled else 'OFF'})"
    )

    cluster_method = (
        getattr(config, "DEFAULT_CLUSTER_METHOD", "hierarchical") if args.method == "auto" else args.method
    )
    if args.k is not None and cluster_method in ("hdbscan", "hierarchical"):
        cluster_method = "gmm"
    min_k = int(getattr(config, "MIN_CLUSTERS", 3))
    max_k = int(getattr(config, "MAX_CLUSTERS", 14))
    max_cluster_share = float(getattr(config, "MAX_CLUSTER_SHARE", 0.22))
    pca_dims = int(getattr(config, "GMM_PCA_DIMS", 20))

    probs = None
    macro_names_by_cid = {}
    if cluster_method == "hierarchical":
        min_macro_ratio = float(getattr(config, "MACRO_MIN_CLUSTER_RATIO", 0.02))
        print("\n[3/3] Analyzing Taste Macro-Genres & Sub-Vibes (Hybrid CLAP + Global Taxonomy)...")
        labels, cluster_centers, probs, macro_names_by_cid = fit_hierarchical_macro_clusters(
            kept_embeddings,
            weights,
            kept_track_ids,
            metadata,
            min_macro_ratio=min_macro_ratio,
        )
        n_clusters = len(cluster_centers)
        noise_cnt = int(np.sum(labels < 0))
        print(f"      -> Discovered {n_clusters} macro-genre clusters ({noise_cnt} unclustered / eclectic tracks)")
    elif cluster_method == "hdbscan":
        umap_dims = int(getattr(config, "HDBSCAN_UMAP_DIMS", 10))
        min_ratio = float(getattr(config, "HDBSCAN_MIN_CLUSTER_RATIO", 0.024))
        print(f"\n[3/3] Analyzing Taste Sub-Clusters (UMAP-{umap_dims} + HDBSCAN Density)...")
        labels, cluster_centers, probs, bic_scores = fit_hdbscan_clusters(
            kept_embeddings,
            weights,
            umap_dims=umap_dims,
            min_cluster_ratio=min_ratio,
            max_cluster_share=max_cluster_share,
        )
        n_clusters = len(cluster_centers)
        noise_cnt = int(np.sum(labels < 0))
        print(f"      -> Discovered {n_clusters} dense clusters ({noise_cnt} unclustered / eclectic outlier tracks)")
    else:
        cluster_method = "gmm"
        print(f"\n[3/3] Analyzing Taste Sub-Clusters (Centered PCA-{pca_dims} + GMM + BIC)...")
        labels, cluster_centers, probs, bic_scores = fit_gmm_clusters(
            kept_embeddings,
            weights,
            min_k=min_k,
            max_k=max_k,
            fixed_k=args.k,
            pca_dims=pca_dims,
            max_cluster_share=max_cluster_share,
        )
        n_clusters = len(cluster_centers)
        if bic_scores:
            bic_line = " | ".join(f"k={kk}:{vv:.0f}" for kk, vv in sorted(bic_scores.items()))
            print(f"      -> Selected k={n_clusters} via BIC ({bic_line})")

    master_centroid = np.average(kept_embeddings, axis=0, weights=weights)
    mc_norm = np.linalg.norm(master_centroid)
    if mc_norm > 0:
        master_centroid = master_centroid / mc_norm

    global_genre_counts = {}
    for tid in kept_track_ids:
        g_str = metadata.get(tid, {}).get("genres", "")
        if g_str:
            for g in {g.strip().lower() for g in g_str.split(",") if g.strip()}:
                global_genre_counts[g] = global_genre_counts.get(g, 0) + 1

    total_tracks_count = max(1, len(kept_track_ids))
    used_vibe_names = set()
    used_artists = set()
    clusters_out = []
    raw_to_seq_id = {}

    for raw_cid in range(n_clusters):
        cluster_idx = np.where(labels == raw_cid)[0]
        cluster_size = len(cluster_idx)
        if cluster_size == 0:
            continue

        seq_cid = len(clusters_out)
        raw_to_seq_id[raw_cid] = seq_cid

        center = cluster_centers[raw_cid]
        c_norm = np.linalg.norm(center)
        if c_norm > 0:
            center = center / c_norm

        cluster_weight_sum = float(weights[cluster_idx].sum())
        weighted_share_pct = round((cluster_weight_sum / total_weight_sum) * 100.0, 1)
        raw_pct = round((cluster_size / len(kept_embeddings)) * 100.0, 1)

        genre_freq = {}
        for idx in cluster_idx:
            tid = kept_track_ids[idx]
            t_weight = float(weights[idx])
            g_str = metadata.get(tid, {}).get("genres", "")
            if g_str:
                for g in (g.strip().lower() for g in g_str.split(",") if g.strip()):
                    genre_freq[g] = genre_freq.get(g, 0.0) + t_weight

        tfidf_genres = {}
        for g, freq in genre_freq.items():
            idf = math.log((total_tracks_count + 1.0) / (global_genre_counts.get(g, 1) + 1.0))
            tfidf_genres[g] = freq * (max(0.0, idf) ** 0.7)

        top_genres = sorted(tfidf_genres.items(), key=lambda x: x[1], reverse=True)
        top_genre_names = [g[0].title() for g in top_genres[:3]]

        similarities = cosine_similarity([center], kept_embeddings[cluster_idx])[0]
        cw_log = np.log1p(np.maximum(0.0, weights[cluster_idx]))
        cw_log_max = float(np.max(cw_log)) if len(cw_log) else 0.0
        recency_factor = (0.55 + 0.45 * (cw_log / cw_log_max)) if cw_log_max > 1e-9 else np.ones_like(similarities)
        skip_factors = np.array(
            [
                0.35 if float(skip_ratios.get(kept_track_ids[g_i], 0.0) or 0.0) >= 0.65 else 1.0
                for g_i in cluster_idx
            ],
            dtype=float,
        )
        anchor_scores = similarities * recency_factor * skip_factors
        top_indices = np.argsort(anchor_scores)[::-1][:10]

        anchor_tracks = []
        for idx in top_indices:
            global_idx = cluster_idx[idx]
            tid = kept_track_ids[global_idx]
            info_t = metadata.get(tid, {})
            anchor_tracks.append(
                {
                    "name": info_t.get("name", "Unknown"),
                    "artist": info_t.get("artists", "Unknown"),
                    "similarity": round(float(similarities[idx]), 3),
                }
            )

        auto_vibe_title = macro_names_by_cid.get(raw_cid) or build_vibe_label(
            seq_cid,
            top_genre_names,
            anchor_tracks,
            cluster_size,
            used_vibe_names,
            used_artists,
        )
        vibe_title = custom_labels.get(str(seq_cid)) or auto_vibe_title
        telemetry = _compute_cluster_telemetry(cluster_idx, kept_track_ids, metadata)

        subclusters_out, sub_assign = fit_subclusters_for_macro(
            cluster_idx,
            kept_embeddings,
            weights,
            kept_track_ids,
            metadata,
            auto_vibe_title,
            total_weight_sum,
            global_genre_counts,
        )
        for s_tid, s_id in sub_assign.items():
            metadata.setdefault(s_tid, {})["sub_cluster_id"] = int(s_id)

        clusters_out.append(
            {
                "cluster_id": seq_cid,
                "vibe_label": vibe_title,
                "auto_vibe_label": auto_vibe_title,
                "top_genres": top_genre_names,
                "track_count": cluster_size,
                "raw_percentage": raw_pct,
                "weighted_share_pct": weighted_share_pct,
                "anchor_tracks": anchor_tracks,
                "centroid_vector": center.tolist(),
                "telemetry": telemetry,
                "subclusters": subclusters_out,
            }
        )

    if not args.no_llm_names and not macro_names_by_cid:
        if name_clusters_with_ollama(clusters_out, prefs=prefs, custom_labels=custom_labels):
            print("      -> Refined cluster names with local Ollama LLM")

    for c in clusters_out:
        telemetry = c.get("telemetry") or {}
        bpm_str = f" | Avg BPM: {telemetry['avg_bpm']}" if telemetry.get("avg_bpm") is not None else ""
        print(
            f"      -> Cluster {c['cluster_id']}: [{c['vibe_label']}] ({c['track_count']} tracks | "
            f"{c['weighted_share_pct']}% Recency Share | Raw: {c['raw_percentage']}%{bpm_str})"
        )
        if c.get("anchor_tracks"):
            print(f"         Anchor: '{c['anchor_tracks'][0]['name']}' by {c['anchor_tracks'][0]['artist']}")

    for kept_pos, tid in enumerate(kept_track_ids):
        t_meta = metadata.setdefault(tid, {})
        t_meta["recency_weight"] = float(weights[kept_pos])
        raw_cid = int(labels[kept_pos])
        t_meta["cluster_id"] = -1 if raw_cid < 0 else int(raw_to_seq_id.get(raw_cid, -1))
        t_meta["excluded_from_taste"] = False
        if probs is not None and raw_cid >= 0:
            row_p = probs[kept_pos]
            top2_idx = np.argsort(row_p)[::-1][:2]
            t_meta["cluster_probs"] = [
                {"cluster_id": int(raw_to_seq_id.get(int(ci), 0)), "prob": round(float(row_p[ci]), 3)}
                for ci in top2_idx
                if float(row_p[ci]) >= 0.05 and int(ci) in raw_to_seq_id
            ]
        else:
            t_meta.pop("cluster_probs", None)
        if tid in skip_ratios:
            t_meta["skip_ratio"] = skip_ratios[tid]

    for tid in excluded_ids:
        t_meta = metadata.setdefault(tid, {})
        t_meta["recency_weight"] = 0.0
        t_meta["cluster_id"] = -1
        t_meta["excluded_from_taste"] = True
        t_meta.pop("sub_cluster_id", None)
        t_meta.pop("cluster_probs", None)

    atomic_write_json(meta_path, metadata, indent=2)

    yearly_centroids = compute_yearly_centroids(
        kept_track_ids,
        kept_embeddings,
        metadata,
        history_by_id=history_by_id,
        history_by_fp=history_by_fp,
    )

    profile_summary = {
        "cluster_method": cluster_method,
        "embed_backend": embed_backend,
        "master_taste_centroid": master_centroid.tolist(),
        "clusters": clusters_out,
        "unclustered_track_count": int(np.sum(labels < 0)),
        "yearly_centroids": yearly_centroids,
        "session_filters": {
            "active_provider": eff_provider,
            "embed_backend": embed_backend,
            "avoid_artists": avoid_artists,
            "avoid_genres": avoid_genres,
            "excluded_track_count": len(excluded_ids),
            "skip_penalty_enabled": skip_penalty_enabled,
            "half_life_days": half_life_days,
            "era_start": args.era_start,
            "era_end": args.era_end,
        },
    }
    print("\n[3/3] Exporting Taste Profile Summary & Metadata Weights...")
    summary_out_path = os.path.join(base_dir, "taste_profile_summary.json")
    atomic_write_json(summary_out_path, profile_summary, indent=2)

    print("      ✅ Saved 'taste_profile_summary.json' and updated 'track_metadata.json'")
    print("\n🚀 Stage 2 Complete! Your musical identity is now fully vectorized.")


if __name__ == "__main__":
    main()
