import http.client
import io
import json
import math
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STAGE1_DIR = os.path.join(ROOT_DIR, "01_Data_Extractor")
STAGE2_DIR = os.path.join(ROOT_DIR, "02_Vector_Core")
STAGE3_DIR = os.path.join(ROOT_DIR, "03_Agentic_Engine")
for _p in (ROOT_DIR, STAGE1_DIR, STAGE2_DIR, STAGE3_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import agent_dj
import audio_scorer
import automation_runner
import clap_embedder
import config
import core.io_utils
import core.playlist_utils
import core.preferences
import core.spotify_helpers
import deezer_audio_client as dz
import discovery_engine
import history_importer
import library_hygiene
import llm_parser
import llm_providers
import taste_clusterer
import utils
import view_taste_map
import web_app
import ytmusic_client


class TestPhase1CoreHardening(unittest.TestCase):
    def test_core_split_reexports_and_file_locks(self):
        self.assertIs(utils.atomic_write_json, core.io_utils.atomic_write_json)
        self.assertIs(utils.save_user_preferences, core.preferences.save_user_preferences)
        self.assertIs(utils.format_playlist_csv, core.playlist_utils.format_playlist_csv)
        self.assertIs(utils.add_items_to_spotify_playlist, core.spotify_helpers.add_items_to_spotify_playlist)
        l1 = utils.get_file_lock("/tmp/a.json")
        l2 = utils.get_file_lock("/tmp/a.json")
        self.assertIs(l1, l2)

    def test_atomic_write_json_sanitizes_nan_and_inf(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "nan_test.json")
            utils.atomic_write_json(path, {"ok": 1.5, "bad_nan": float("nan"), "bad_inf": float("inf")})
            raw = open(path, "r", encoding="utf-8").read()
            self.assertNotIn("NaN", raw)
            self.assertNotIn("Infinity", raw)
            parsed = json.loads(raw)
            self.assertIsNone(parsed["bad_nan"])
            self.assertIsNone(parsed["bad_inf"])
            self.assertEqual(parsed["ok"], 1.5)

    def test_sanitize_llm_url_blocks_ipv4_mapped_ipv6_and_query(self):
        default_url = "http://127.0.0.1:11434"
        self.assertEqual(utils._sanitize_llm_url("http://[::ffff:169.254.169.254]:80"), default_url)
        self.assertEqual(utils._sanitize_llm_url("http://127.0.0.1:11434?x=1"), default_url)
        self.assertEqual(utils._sanitize_llm_url("http://127.0.0.1:11434#frag"), default_url)

    def test_is_real_audio_features_rejects_nan_inf_bool(self):
        self.assertFalse(utils.is_real_audio_features({"bpm": float("nan"), "energy": 0.5, "valence": 0.5, "source": "reccobeats"}))
        self.assertFalse(utils.is_real_audio_features({"bpm": float("inf"), "energy": 0.5, "valence": 0.5, "source": "reccobeats"}))
        self.assertFalse(utils.is_real_audio_features({"bpm": True, "energy": 0.5, "valence": 0.5, "source": "reccobeats"}))
        self.assertTrue(utils.is_real_audio_features({"bpm": 124.0, "energy": 0.7, "valence": 0.6, "source": "reccobeats"}))

    def test_comma_named_artist_and_csv_formula_neutralization(self):
        self.assertTrue(utils.matches_avoided_artist("Tyler, The Creator", ["Tyler, The Creator"]))
        self.assertEqual(
            utils.get_track_fingerprint("EARFQUAKE", ["Tyler, The Creator"]),
            utils.get_track_fingerprint("EARFQUAKE", "Tyler, The Creator"),
        )
        csv_text = utils.format_playlist_csv(
            {
                "tracks": [
                    {"id": "1", "name": "=cmd|' /C calc'!A0", "artist": "+Evil", "source": "New", "bpm": 120, "energy": 0.5, "valence": 0.5}
                ]
            }
        )
        self.assertIn("'=cmd", csv_text)
        self.assertIn("'+Evil", csv_text)

    def test_zip_duplicate_basename_disambiguation_and_direct_json_cap(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("a/endsong_0.json", b"[]")
                zf.writestr("b/endsong_0.json", b"[]")
            res = utils.extract_uploaded_history_bytes("hist.zip", buf.getvalue(), dest_dir=tmpdir)
            self.assertEqual(len(res["saved_files"]), 2)
            self.assertNotEqual(res["saved_files"][0], res["saved_files"][1])

            with patch.object(core.io_utils, "MAX_HISTORY_MEMBER_BYTES", 10):
                with self.assertRaises(ValueError):
                    utils.extract_uploaded_history_bytes("big.json", b"[" + b" " * 20 + b"]", dest_dir=tmpdir)


class TestPhase2And3Stage1And2Hardening(unittest.TestCase):
    def test_clap_macro_genre_rules_no_shadowing(self):
        self.assertEqual(clap_embedder.map_tags_to_macro_genres(["post-rock"]), ["alternative / indie"])
        self.assertEqual(clap_embedder.map_tags_to_macro_genres(["new jack swing"]), ["r&b"])
        self.assertEqual(clap_embedder.map_tags_to_macro_genres(["rhythm and blues"]), ["r&b"])
        self.assertEqual(clap_embedder.map_tags_to_macro_genres(["dancehall"]), ["reggae / caribbean"])

    def test_taste_clusterer_strong_recency_curve_and_era_mode(self):
        now = datetime(2026, 11, 20, tzinfo=timezone.utc)
        meta = {
            "t_unplayed": {"name": "Dormant", "artists": "Art A", "alt_ids": []},
            "t_recent": {"name": "Hot", "artists": "Art B", "alt_ids": []},
        }
        profile = {"tracks": {"short_term": [{"id": "t_recent"}]}, "recently_played": []}
        w_live = taste_clusterer.compute_recency_weights(
            ["t_unplayed", "t_recent"], meta, profile, now=now
        )
        self.assertAlmostEqual(float(w_live[0]), 0.03, places=3)
        self.assertGreater(float(w_live[1]), float(w_live[0]) * 50)

        # Past era mode: zero live boosts, 0.0 floor for unplayed tracks
        w_era = taste_clusterer.compute_recency_weights(
            ["t_unplayed", "t_recent"], meta, profile, era_end=2022, now=now
        )
        self.assertEqual(float(w_era[0]), 0.0)
        self.assertEqual(float(w_era[1]), 0.0)

    def test_safe_json_for_script_escapes_html_and_line_separators(self):
        raw = view_taste_map._safe_json_for_script({"x": "</SCRIPT><!--\u2028\u2029"})
        self.assertNotIn("</SCRIPT>", raw)
        self.assertNotIn("<!--", raw)
        self.assertNotIn("\u2028", raw)
        self.assertNotIn("\u2029", raw)

    def test_deezer_transient_error_not_negatively_cached(self):
        cache = {}
        with patch.object(dz, "_polite_deezer_get", return_value=(None, False)):
            res = dz.search_deezer_track("Song", "Artist", cache=cache)
        self.assertFalse(res["found"])
        self.assertTrue(res.get("_transient_error"))
        self.assertEqual(cache, {})

    def test_history_importer_nested_walk_and_skip_only_retention(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            nested = os.path.join(tmpdir, "Spotify Extended Streaming History")
            os.makedirs(nested, exist_ok=True)
            entries = [
                {
                    "ts": "2025-05-01T12:00:00Z",
                    "ms_played": 5000,
                    "skipped": True,
                    "master_metadata_track_name": "Skipped Song",
                    "master_metadata_album_artist_name": "Art Skip",
                    "spotify_track_uri": "spotify:track:4cOdK2wGLETKBW3PvgPWqT",
                },
                # Duplicate of same stream should be deduped
                {
                    "ts": "2025-05-01T12:00:00Z",
                    "ms_played": 5000,
                    "skipped": True,
                    "master_metadata_track_name": "Skipped Song",
                    "master_metadata_album_artist_name": "Art Skip",
                    "spotify_track_uri": "spotify:track:4cOdK2wGLETKBW3PvgPWqT",
                },
            ]
            with open(os.path.join(nested, "Streaming_History_Audio_2025.json"), "w", encoding="utf-8") as f:
                json.dump(entries, f)

            stats, summary = history_importer.import_history_with_stats(tmpdir)
            self.assertEqual(summary["files_processed"], 1)
            self.assertIn("4cOdK2wGLETKBW3PvgPWqT", stats)
            row = stats["4cOdK2wGLETKBW3PvgPWqT"]
            self.assertEqual(row["play_count"], 0)
            self.assertEqual(row["skip_count"], 1)
            self.assertEqual(len(row.get("skip_timestamps") or []), 1)

    def test_ytm_windows_cmd_curl_unescaping_and_automation_list_url(self):
        cmd_curl = 'curl ^"https://music.youtube.com/browse^" -H ^"Cookie: a=1^&b=2^" -H ^"Authorization: SAPISIDHASH 1_x^"'
        parsed = ytmusic_client._parse_browser_headers_text(cmd_curl)
        self.assertEqual(parsed["Cookie"], "a=1&b=2")
        self.assertEqual(
            automation_runner._extract_playlist_id("https://music.youtube.com/playlist?list=PL_abc-123_XYZ_999"),
            "PL_abc-123_XYZ_999",
        )


class TestPhase4Stage3Hardening(unittest.TestCase):
    def test_clap_modality_gap_audio_verified_outranks_inflated_text_fallback(self):
        import clap_embedder as ce

        with tempfile.TemporaryDirectory() as tmpdir:
            dz_p = os.path.join(tmpdir, "dz.json")
            alb_p = os.path.join(tmpdir, "alb.json")
            dsp_p = os.path.join(tmpdir, "dsp.json")
            utils.atomic_write_json(dz_p, {})
            utils.atomic_write_json(alb_p, {})
            utils.atomic_write_json(dsp_p, {})

            prompt_vec = np.zeros(512, dtype=np.float32)
            prompt_vec[0] = 1.0
            taste_vec = np.zeros(512, dtype=np.float32)
            taste_vec[1] = 1.0

            # Audio verified track has realistic CLAP text-audio cosine (~0.35),
            # while text-fallback track has inflated CLAP text-text cosine (~0.80).
            audio_vec = np.zeros(512, dtype=np.float32)
            audio_vec[0] = 0.35
            audio_vec[2] = math.sqrt(1.0 - 0.35**2)
            text_vec = np.zeros(512, dtype=np.float32)
            text_vec[0] = 0.80
            text_vec[3] = math.sqrt(1.0 - 0.80**2)

            cands = [
                {"id": "unverified_text", "name": "No Preview", "artist": "Art T", "source": "New Discovery"},
                {"id": "verified_audio", "name": "Real Audio", "artist": "Art A", "source": "New Discovery"},
            ]
            fake_model = SimpleNamespace(is_clap=True, _clap_device="cpu")

            def fake_search_dz(title, artist, cache=None):
                if "Real Audio" in title:
                    return {"found": True, "v": 2, "deezer_id": 1, "preview_url": "https://dz/1.mp3"}
                return {"found": False, "v": 2}

            with (
                patch.object(dz, "DEEZER_CACHE_PATH", dz_p),
                patch.object(dz, "DEEZER_ALBUM_GENRES_CACHE_PATH", alb_p),
                patch.object(dz, "DSP_CACHE_PATH", dsp_p),
                patch.object(dz, "search_deezer_track", side_effect=fake_search_dz),
                patch.object(dz, "download_preview_waveform", return_value=(np.ones(48000, dtype=np.float32), "https://dz/1.mp3")),
                patch.object(dz, "extract_dsp_audio_features", return_value={"bpm": 120.0, "energy": 0.6, "valence": 0.5, "source": "dsp"}),
                patch.object(ce, "embed_audio_waveform", return_value=audio_vec),
                patch.object(ce, "embed_texts_clap", return_value=np.vstack([text_vec])),
            ):
                reranked, _ = audio_scorer.verify_and_rerank_discovery_candidates(
                    cands, prompt_vec, taste_vec, None, fake_model, stage2_dir=tmpdir, taste_weight=0.0
                )

            self.assertEqual(reranked[0]["id"], "verified_audio")
            self.assertTrue(reranked[0]["audio_verified"])

    def test_stratified_shortlist_never_starves_local_on_large_target_size(self):
        local = [{"id": f"l{i}", "name": f"L{i}", "artist": f"LA{i}", "source": "Local Library"} for i in range(40)]
        disc = [{"id": f"d{i}", "name": f"D{i}", "artist": f"DA{i}", "source": "New Discovery"} for i in range(60)]
        shortlist, _ = audio_scorer.build_stratified_curator_shortlist(
            local, disc, target_size=50, target_local_count=15, max_candidates=45
        )
        loc_cnt = sum(1 for t in shortlist if t["source"] == "Local Library")
        self.assertGreaterEqual(loc_cnt, 10)
        self.assertEqual(len(shortlist), 45)

    def test_subcluster_centroid_preserves_zero_recency(self):
        embs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        meta = {
            "t0": {"cluster_id": 0, "sub_cluster_id": 0, "recency_weight": 0.0},
            "t1": {"cluster_id": 0, "sub_cluster_id": 0, "recency_weight": 1.0},
        }
        centroid, _ = audio_scorer.compute_subcluster_centroid(embs, ["t0", "t1"], meta, 0, 0)
        # t1 (weight 1.0) must dominate t0 (weight 0.0 -> clamped to 0.03, NOT 1.0!)
        self.assertGreater(float(centroid[1]), float(centroid[0]) * 10)

    def test_agent_dj_target_size_zero_ignored_and_flow_mode_aligned(self):
        session = agent_dj.DJChatSession()
        pipe = llm_providers.UnifiedLLMClient(backend="openai", cloud_model="gpt-4o-mini", api_key="sk-test")
        pipe.generate_json = MagicMock(
            return_value=json.dumps(
                {
                    "assistant_reply": "Ramped up the energy.",
                    "action": "resequence",
                    "target_size": 0,
                    "flow_mode": "energy_ramp",
                }
            )
        )
        tracks = [{"id": f"t{i}", "name": f"Song {i}", "artist": f"Art {i}"} for i in range(15)]
        _, plan = session.plan_chat_turn(pipe, "ramp energy", tracks)
        self.assertIsNone(plan.get("target_size"))
        self.assertEqual(plan.get("flow_mode"), "energy_ramp")
        # Untrusted playlist content must be in user_msg (arg 1), NOT system_msg (arg 0)
        sys_arg, usr_arg = pipe.generate_json.call_args.args[:2]
        self.assertNotIn("Song 0", sys_arg)
        self.assertIn("Song 0", usr_arg)

    def test_llm_providers_schema_union_and_unknown_backend_and_redaction(self):
        g = llm_providers._to_gemini_schema({"type": ["integer", "null"]})
        self.assertEqual(g["type"], "INTEGER")
        self.assertTrue(g["nullable"])

        bad = llm_providers.UnifiedLLMClient(backend="nonexistent")
        with self.assertRaises(ValueError):
            bad.generate_json("sys", "usr")

        test_bad = llm_providers.test_llm_connection(backend="nonexistent")
        self.assertFalse(test_bad["ok"])

        # Redacts key loaded from env even when caller passed api_key=None
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "sk-secret-env-key-9999"}, clear=False),
            patch("requests.post", side_effect=RuntimeError("Boom sk-secret-env-key-9999")),
        ):
            res = llm_providers.test_llm_connection(backend="openai", api_key=None)
        self.assertFalse(res["ok"])
        self.assertNotIn("sk-secret-env-key-9999", res.get("error", ""))
        self.assertIn("[REDACTED]", res.get("error", ""))

    def test_llm_parser_90_bpm_not_size_and_range_dos_clamped(self):
        c = llm_parser.parse_prompt_heuristic("Make a 90 bpm chill playlist")
        self.assertEqual(c["playlist_size"], 30)
        self.assertEqual(c["min_bpm"], 90)

        plan = llm_parser.parse_refinement_heuristic("drop 1-99999999 and add 0 songs", [{"id": "1"}, {"id": "2"}])
        self.assertEqual(plan["drop_indices"], [0, 1])
        self.assertEqual(plan["delta_tracks"], 0)

        self.assertEqual(
            llm_parser.extract_json_object('<think>unclosed reasoning {"a": 1}'),
            None,
        )
        self.assertEqual(
            llm_parser.extract_json_object('note {bad} real: {"ok": true}'),
            {"ok": True},
        )

    def test_discovery_vibe_bridge_none_af_and_locked_swap_and_order_trim(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            last_p = os.path.join(tmpdir, "last.json")
            arch_dir = os.path.join(tmpdir, "arch")
            with (
                patch.object(discovery_engine, "LAST_PL_PATH", last_p),
                patch.object(config, "PLAYLIST_HISTORY_DIR", arch_dir),
            ):
                ws = discovery_engine.WarmDiscoverySession()
                ws.local_ids = ["t0", "t1", "t2", "t3"]
                ws.local_embeddings = np.eye(4, dtype=np.float32)
                ws.local_meta = {
                    f"t{i}": {
                        "name": f"Song {i}",
                        "artists": f"Artist {i}",
                        "genres": "indie",
                        "audio_features": {"bpm": None, "energy": None, "source": "reccobeats"},
                    }
                    for i in range(4)
                }
                ws._vectors_sig = ws._stage2_sig()
                with patch.object(ws, "_ensure_vectors_loaded"), patch.object(ws, "warm_up"):
                    bridge = ws.generate_vibe_bridge("t0", "t3", steps=4)
                self.assertEqual(len(bridge["playlist"]["tracks"]), 4)

                # Swap must refuse a locked track
                ws.toggle_track_lock("t0", locked=True)
                ws.last_candidates = [{"id": "t9", "name": "Alt", "artist": "AltArt"}]
                with self.assertRaises(ValueError):
                    ws.swap_track(0)

                # Order-preserving trim keeps locked track at end in original relative order
                ws.toggle_track_lock("t0", locked=False)
                ws.toggle_track_lock("t3", locked=True)
                chat_res = ws.chat_refine("trim to 2", fast=True)
                kept_ids = [t["id"] for t in chat_res["playlist"]["tracks"]]
                self.assertEqual(kept_ids, ["t0", "t3"])


class TestPhase5And6WebAndPackagingHardening(unittest.TestCase):
    def test_non_loopback_requires_allow_lan_and_port_csrf_enforced(self):
        with self.assertRaises(ValueError):
            web_app.create_server(host="0.0.0.0", port=0, allow_lan=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            prefs_file = os.path.join(tmpdir, "prefs.json")
            arch_dir = os.path.join(tmpdir, "arch")
            with (
                patch.object(config, "USER_PREFS_FILE", prefs_file),
                patch.object(config, "PLAYLIST_HISTORY_DIR", arch_dir),
            ):
                server, app_ctx = web_app.create_server(host="127.0.0.1", port=0)
                port = server.server_address[1]
                th = threading.Thread(target=server.serve_forever, daemon=True)
                th.start()
                try:
                    # Cross-port Origin on loopback must be blocked with 403
                    bad_port = port + 1 if port < 65000 else port - 1
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/preferences",
                        data=b'{"default_playlist_size": 20}',
                        headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{bad_port}"},
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(req, timeout=5)
                    self.assertEqual(ctx.exception.code, 403)
                    ctx.exception.close()

                    # CSP header present on GET /
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                        self.assertIn("default-src 'self'", resp.headers.get("Content-Security-Policy", ""))

                    # Dead endpoints return 404
                    for dead_path in ("/api/jobs/snapshot", "/api/spotify/queue", "/api/spotify/now-playing", "/api/session/exclusions"):
                        with self.assertRaises(urllib.error.HTTPError) as ctx404:
                            urllib.request.urlopen(f"http://127.0.0.1:{port}{dead_path}", timeout=5)
                        self.assertEqual(ctx404.exception.code, 404)
                        ctx404.exception.close()

                    # Invalid backend on /api/llm/test returns 400
                    req_llm = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/llm/test",
                        data=json.dumps({"backend": "bogus_llm"}).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx400:
                        urllib.request.urlopen(req_llm, timeout=5)
                    self.assertEqual(ctx400.exception.code, 400)
                    ctx400.exception.close()

                    # Studio error emits run_error SSE event (not error)
                    with patch.object(app_ctx["warm_session"], "generate", side_effect=RuntimeError("Synthetic boom")):
                        req_st = urllib.request.Request(
                            f"http://127.0.0.1:{port}/api/studio/generate/start",
                            data=json.dumps({"prompt": "fail test"}).encode("utf-8"),
                            headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req_st, timeout=5) as resp_st:
                            rid = json.loads(resp_st.read().decode("utf-8"))["run_id"]
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/studio/generate/stream?run_id={rid}", timeout=5) as resp_sse:
                            sse_body = resp_sse.read().decode("utf-8")
                        self.assertIn("event: run_error", sse_body)
                        self.assertIn("Synthetic boom", sse_body)

                    # Archive activate promotes archived playlist to warm_session.last_playlist
                    pid = utils.save_playlist_to_archive(
                        {
                            "playlist_name": "Archived Gem",
                            "tracks": [{"id": "4cOdK2wGLETKBW3PvgPWqT", "name": "Song", "artist": "Art"}],
                        },
                        archive_dir=arch_dir,
                    )
                    with patch.object(discovery_engine, "LAST_PL_PATH", os.path.join(tmpdir, "last.json")):
                        req_act = urllib.request.Request(
                            f"http://127.0.0.1:{port}/api/playlists/archive/activate",
                            data=json.dumps({"playlist_id": pid}).encode("utf-8"),
                            headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req_act, timeout=5) as resp_act:
                            act_body = json.loads(resp_act.read().decode("utf-8"))
                        self.assertEqual(act_body["playlist"]["playlist_name"], "Archived Gem")
                        self.assertEqual(app_ctx["warm_session"].last_playlist["playlist_name"], "Archived Gem")
                finally:
                    app_ctx["stop_event"].set()
                    app_ctx["studio_runs"].cancel_all()
                    server.shutdown()
                    server.server_close()
                    th.join(timeout=2)

    def test_packaging_run_sh_pure_lf_and_config_port_guard(self):
        with open(os.path.join(ROOT_DIR, "run.sh"), "rb") as f:
            raw = f.read()
        self.assertNotIn(b"\r", raw)
        with patch.dict(os.environ, {"MUSIC_ANALYZER_PORT": "not-a-port"}, clear=False):
            self.assertEqual(config._parse_port_env(8765), 8765)
        with patch.dict(os.environ, {"MUSIC_ANALYZER_PORT": "99999"}, clear=False):
            self.assertEqual(config._parse_port_env(8765), 8765)
        with patch.dict(os.environ, {"MUSIC_ANALYZER_PORT": "9001"}, clear=False):
            self.assertEqual(config._parse_port_env(8765), 9001)


if __name__ == "__main__":
    unittest.main()
