"""Atomic file I/O, per-path locking, history upload extraction, and pipeline freshness."""

import importlib.util
import io
import json
import math
import os
import re
import sys
import threading
import time
import uuid
import zipfile
from contextlib import contextmanager

import config

_FILE_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS = {}
_OPENVINO_DEVICES_CACHE = None


def get_file_lock(path):
    """Return a process-wide reentrant lock for a normalized file path."""
    key = os.path.normcase(os.path.abspath(str(path or "")))
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _FILE_LOCKS[key] = lock
        return lock


def configure_utf8_stdio():
    """Safely configure stdout/stderr to UTF-8 with replacement on unsupported consoles."""
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _replace_with_retry(src, dst, max_attempts=5):
    """Replace dst with src, retrying briefly if Windows Defender/Indexers hold a transient lock."""
    for attempt in range(max_attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == max_attempts - 1:
                raise
            time.sleep(0.08 * (attempt + 1))


def _sanitize_json_value(obj):
    """Recursively replace non-finite floats (NaN/Inf) with None so JSON stays strictly RFC 8259 valid."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json_value(v) for v in obj]
    return obj


@contextmanager
def atomic_output_file(path, binary=False, mode=None):
    """Replace path only after its temporary file has been written and flushed."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}.tmp"
    try:
        if mode is not None and os.name != "nt":
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            fd = os.open(tmp_path, flags, mode)
            handle = os.fdopen(
                fd,
                "wb" if binary else "w",
                encoding=None if binary else "utf-8",
                newline=None if binary else "\n",
            )
        else:
            handle = open(
                tmp_path,
                "wb" if binary else "w",
                encoding=None if binary else "utf-8",
                newline=None if binary else "\n",
            )
        with handle as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        if mode is not None:
            try:
                os.chmod(tmp_path, mode)
            except OSError:
                pass
        _replace_with_retry(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def atomic_write_text(path, text, mode=None):
    """Atomically write UTF-8 text to path."""
    with atomic_output_file(path, binary=False, mode=mode) as f:
        f.write(text)


def atomic_write_json(path, data, indent=2, mode=None):
    """Atomically serialize strict JSON data (no NaN/Infinity) to path in UTF-8."""
    clean = _sanitize_json_value(data)
    payload = json.dumps(clean, indent=indent, ensure_ascii=False, allow_nan=False)
    atomic_write_text(path, payload, mode=mode)


def load_json_safe(path, default=None):
    """Load JSON file safely, returning default if missing or malformed."""
    if not path or not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def get_openvino_devices(refresh=False):
    """Detect available OpenVINO devices safely and cache result for low-overhead telemetry polling."""
    global _OPENVINO_DEVICES_CACHE
    if _OPENVINO_DEVICES_CACHE is not None and not refresh:
        return {
            **_OPENVINO_DEVICES_CACHE,
            "raw": list(_OPENVINO_DEVICES_CACHE["raw"]),
            "descriptions": list(_OPENVINO_DEVICES_CACHE["descriptions"]),
        }

    try:
        from openvino import Core

        core = Core()
        raw_devices = list(core.available_devices)
        descriptions = []
        for dev in raw_devices:
            try:
                descriptions.append(core.get_property(dev, "FULL_DEVICE_NAME"))
            except Exception:
                descriptions.append(dev)

        npu_dev = next((d for d in raw_devices if str(d).upper().startswith("NPU")), None)
        gpu_dev = next((d for d in raw_devices if str(d).upper().startswith("GPU")), None)
        cpu_dev = next((d for d in raw_devices if str(d).upper() == "CPU"), "CPU")
        info = {
            "raw": raw_devices,
            "npu": npu_dev,
            "gpu": gpu_dev,
            "cpu": cpu_dev,
            "descriptions": descriptions if descriptions else ["CPU"],
        }
    except Exception:
        info = {
            "raw": ["CPU"],
            "npu": None,
            "gpu": None,
            "cpu": "CPU",
            "descriptions": ["CPU"],
        }

    _OPENVINO_DEVICES_CACHE = {
        **info,
        "raw": list(info["raw"]),
        "descriptions": list(info["descriptions"]),
    }
    return info


def find_local_plotly_js():
    """Locate a local plotly.min.js bundle from web_ui/vendor or the installed plotly package."""
    vendor_path = os.path.join(config.BASE_DIR, "web_ui", "vendor", "plotly.min.js")
    if os.path.isfile(vendor_path):
        return vendor_path
    spec = importlib.util.find_spec("plotly")
    if spec and spec.origin:
        pkg_dir = os.path.dirname(spec.origin)
        pkg_plotly = os.path.join(pkg_dir, "package_data", "plotly.min.js")
        if os.path.isfile(pkg_plotly):
            return pkg_plotly
    return None


def _file_mtime(path):
    try:
        return os.stat(path).st_mtime
    except OSError:
        return None


def _read_npz_embed_backend(npz_path):
    """Best-effort read of embed_backend metadata stored inside taste_vectors.npz."""
    try:
        import numpy as np

        with np.load(npz_path, allow_pickle=False) as d:
            if "embed_backend" in d:
                val = d["embed_backend"]
                if hasattr(val, "item"):
                    val = val.item()
                s = str(val or "").strip().lower()
                if s in ("minilm", "clap"):
                    return s
    except Exception:
        pass
    return None


def compute_pipeline_freshness(base_dir=None):
    """Detect missing or stale artifacts across Stage 1 (Spotify/YTM), Stage 2, and Taste Map."""
    from core.preferences import get_effective_preferences

    root = base_dir or config.BASE_DIR
    ext_stats = os.path.join(root, "01_Data_Extractor", "extended_history_stats.json")
    s1_profile = os.path.join(root, "01_Data_Extractor", "user_music_profile.json")
    ytm_profile = getattr(
        config, "YTMUSIC_PROFILE_FILE", os.path.join(root, "01_Data_Extractor", "ytmusic_profile.json")
    )
    if base_dir and not ytm_profile.startswith(os.path.abspath(root)):
        ytm_profile = os.path.join(root, "01_Data_Extractor", "ytmusic_profile.json")
    s2_vecs = os.path.join(root, "02_Vector_Core", "taste_vectors.npz")
    s2_sum = os.path.join(root, "02_Vector_Core", "taste_profile_summary.json")
    map_data = os.path.join(root, "02_Vector_Core", "taste_map_data.json")
    map_html = os.path.join(root, "taste_map.html")

    ext_t = _file_mtime(ext_stats)
    s1_t = _file_mtime(s1_profile)
    ytm_t = _file_mtime(ytm_profile)
    s2_vec_t = _file_mtime(s2_vecs)
    s2_sum_t = _file_mtime(s2_sum)
    map_data_t = _file_mtime(map_data)
    map_html_t = _file_mtime(map_html)

    stage1_spotify_exists = s1_t is not None
    stage1_ytm_exists = ytm_t is not None
    stage1_exists = stage1_spotify_exists or stage1_ytm_exists
    stage2_exists = (s2_vec_t is not None) and (s2_sum_t is not None)
    map_exists = (map_data_t is not None) or (map_html_t is not None)

    stale_reasons = []
    stage2_stale = False
    if stage2_exists:
        prefs = get_effective_preferences()
        newest_s1 = max([t for t in (s1_t, ytm_t) if t is not None], default=None)
        if newest_s1 is not None and (newest_s1 > s2_vec_t or newest_s1 > s2_sum_t):
            stage2_stale = True
            stale_reasons.append("Stage 1 profile updated more recently than Stage 2 vectors/clusters.")
        if ext_t is not None and ext_t > s2_sum_t:
            stage2_stale = True
            stale_reasons.append("Extended History stats updated more recently than Stage 2 clusters.")
        s2_sum_data = load_json_safe(s2_sum)
        if isinstance(s2_sum_data, dict):
            built_prov = str(((s2_sum_data.get("session_filters") or {}).get("active_provider")) or "").strip().lower()
            cur_prov = str(prefs.get("active_provider", "spotify")).strip().lower()
            if (
                built_prov in ("spotify", "ytmusic", "unified")
                and cur_prov in ("spotify", "ytmusic", "unified")
                and built_prov != cur_prov
            ):
                stage2_stale = True
                stale_reasons.append(f"Active provider is '{cur_prov}', but Stage 2 vectors were built for '{built_prov}'.")

            built_backend = str(
                s2_sum_data.get("embed_backend")
                or ((s2_sum_data.get("session_filters") or {}).get("embed_backend"))
                or _read_npz_embed_backend(s2_vecs)
                or ""
            ).strip().lower()
            cur_backend = str(prefs.get("embed_backend", "minilm")).strip().lower()
            if built_backend in ("minilm", "clap") and cur_backend in ("minilm", "clap") and built_backend != cur_backend:
                stage2_stale = True
                stale_reasons.append(
                    f"Embedding backend is '{cur_backend}', but Stage 2 vectors were built with '{built_backend}'."
                )

    map_stale = False
    if map_exists and s2_sum_t is not None:
        newest_map = max([t for t in (map_data_t, map_html_t) if t is not None], default=0.0)
        if s2_sum_t > newest_map or map_data_t is None:
            map_stale = True
            stale_reasons.append("Stage 2 taste clusters updated more recently than Taste Map data.")

    return {
        "stage1_exists": stage1_exists,
        "stage1_spotify_exists": stage1_spotify_exists,
        "stage1_ytm_exists": stage1_ytm_exists,
        "stage2_exists": stage2_exists,
        "map_exists": map_exists,
        "stage2_stale": stage2_stale,
        "map_stale": map_stale,
        "stale_reasons": stale_reasons,
    }


def _is_eligible_history_filename(member_name, is_zip=True):
    base = os.path.basename(str(member_name or "").replace("\\", "/")).strip()
    base_low = base.lower()
    if not base or not base_low.endswith(".json") or base.startswith("."):
        return False, base
    if base_low.startswith("streaming_history_video"):
        return False, base
    is_spotify_hist = "streaming_history_audio" in base_low or "endsong" in base_low
    is_takeout_hist = base_low in ("watch-history.json", "watch_history.json")
    if not (is_spotify_hist or is_takeout_hist):
        if is_zip:
            return False, base
    return True, base


MAX_HISTORY_MEMBER_BYTES = 150 * 1024 * 1024
MAX_HISTORY_TOTAL_BYTES = 500 * 1024 * 1024
MAX_HISTORY_MEMBERS = 200


def extract_uploaded_history_bytes(filename, raw_bytes, dest_dir=None):
    """
    Safely extract Spotify Extended Streaming History / Google Takeout .zip or .json uploads into dest_dir.
    Neutralizes Zip-Slip paths, enforces streaming decompression caps before saving, and validates JSON arrays.
    """
    target_dir = dest_dir or os.path.join(config.BASE_DIR, "extended_history")
    os.makedirs(target_dir, exist_ok=True)
    clean_upload_name = os.path.basename(str(filename or "")).strip()
    lower = clean_upload_name.lower()

    saved_files = []
    skipped_files = []
    used_safe_names = set()

    MAX_MEMBER_BYTES = MAX_HISTORY_MEMBER_BYTES
    MAX_TOTAL_BYTES = MAX_HISTORY_TOTAL_BYTES
    MAX_MEMBERS = MAX_HISTORY_MEMBERS
    STREAM_CHUNK_BYTES = 1024 * 1024

    def _safe_save_json_member(member_name, data_bytes):
        eligible, base = _is_eligible_history_filename(member_name, is_zip=lower.endswith(".zip"))
        if not eligible:
            if base:
                skipped_files.append(base)
            return

        try:
            parsed = json.loads(data_bytes.decode("utf-8"))
            if not isinstance(parsed, list):
                skipped_files.append(base)
                return
        except Exception:
            skipped_files.append(base)
            return

        safe_base = re.sub(r"[^A-Za-z0-9._-]+", "_", base)
        safe_name = safe_base
        if safe_name.lower() in used_safe_names:
            stem, ext = os.path.splitext(safe_base)
            idx = 2
            while f"{stem}_{idx}{ext}".lower() in used_safe_names:
                idx += 1
            safe_name = f"{stem}_{idx}{ext}"
        used_safe_names.add(safe_name.lower())

        out_path = os.path.join(target_dir, safe_name)
        with atomic_output_file(out_path, binary=True) as f:
            f.write(data_bytes)
        saved_files.append(safe_name)

    if lower.endswith(".zip"):
        try:
            cumulative_bytes = 0
            processed_members = 0
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                for info in zf.infolist():
                    posix_name = str(info.filename or "").replace("\\", "/")
                    parts = [p for p in posix_name.split("/") if p]
                    if (
                        posix_name.startswith("/")
                        or ".." in parts
                        or (parts and ":" in parts[0])
                    ):
                        raise ValueError(f"Unsafe path in ZIP archive rejected: {info.filename}")
                    if info.is_dir():
                        continue
                    processed_members += 1
                    if processed_members > MAX_MEMBERS:
                        raise ValueError("ZIP archive exceeds safe extraction limits (too many entries).")

                    eligible, base = _is_eligible_history_filename(posix_name, is_zip=True)
                    if not eligible:
                        if base:
                            skipped_files.append(base)
                        continue

                    if info.file_size > MAX_MEMBER_BYTES:
                        skipped_files.append(base)
                        continue

                    member_buf = bytearray()
                    oversized_member = False
                    with zf.open(info, "r") as member_fp:
                        while True:
                            piece = member_fp.read(STREAM_CHUNK_BYTES)
                            if not piece:
                                break
                            cumulative_bytes += len(piece)
                            if cumulative_bytes > MAX_TOTAL_BYTES:
                                raise ValueError(
                                    "ZIP archive exceeds safe extraction limits (total uncompressed size)."
                                )
                            if len(member_buf) + len(piece) > MAX_MEMBER_BYTES:
                                oversized_member = True
                                break
                            member_buf.extend(piece)

                    if oversized_member:
                        skipped_files.append(base)
                        continue

                    _safe_save_json_member(info.filename, bytes(member_buf))
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Invalid ZIP archive: {exc}") from exc
    elif lower.endswith(".json"):
        if len(raw_bytes) > MAX_MEMBER_BYTES:
            raise ValueError("Uploaded JSON file exceeds safe extraction limits (max 150 MB).")
        _safe_save_json_member(clean_upload_name, raw_bytes)
    else:
        raise ValueError("Unsupported file type. Upload a Spotify Extended History .zip or .json file.")

    return {"saved_files": saved_files, "skipped_files": skipped_files}
