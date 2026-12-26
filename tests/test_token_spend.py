import base64
import importlib.util
import io
import json
import os
import re
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "token_spend.py"
SPEC = importlib.util.spec_from_file_location("token_spend", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def claude_row(msg_id, request_id, timestamp, inp, out, create, read):
    return {
        "timestamp": timestamp,
        "requestId": request_id,
        "message": {
            "id": msg_id,
            "usage": {
                "input_tokens": inp,
                "output_tokens": out,
                "cache_creation_input_tokens": create,
                "cache_read_input_tokens": read,
            },
        },
    }


def codex_row(total, cached, last_total, last_cached):
    return {
        "payload": {
            "info": {
                "total_token_usage": {"total_tokens": total, "cached_input_tokens": cached},
                "last_token_usage": {"total_tokens": last_total, "cached_input_tokens": last_cached},
            }
        }
    }


class TokenSpendTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name) / "home"
        self.home.mkdir()
        self.ledger = Path(self.tmp.name) / "ledger.json"

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *extra):
        out = io.StringIO()
        with redirect_stdout(out):
            MODULE.main(["--home", str(self.home), "--ledger", str(self.ledger), *extra])
        return out.getvalue()

    def test_codex_resume_subtracts_parent_baseline(self):
        # First record is cumulative 1000 with 100 from this turn, so the parent left 900 (360 cached).
        write_jsonl(
            self.home / ".codex" / "sessions" / "2026" / "01" / "05" / "rollout-2026-01-05T01-00-00-a.jsonl",
            [codex_row(1000, 400, 100, 40), codex_row(1500, 600, 500, 200)],
        )
        write_jsonl(
            self.home / ".codex" / "archived_sessions" / "rollout-2025-12-26T01-00-00-b.jsonl",
            [codex_row(50, 10, 50, 10)],
        )

        codex = MODULE.scan_codex(str(self.home))

        first = codex["rollout-2026-01-05T01-00-00-a.jsonl"]
        self.assertEqual(first["all"], 600)
        self.assertEqual(first["fresh"], 360)
        self.assertEqual(first["day"], "2026-01-05")
        archived = codex["rollout-2025-12-26T01-00-00-b.jsonl"]
        self.assertEqual(archived["all"], 50)
        self.assertEqual(archived["fresh"], 40)
        self.assertEqual(archived["day"], "2025-12-26")

    def test_archiving_a_codex_session_keeps_one_ledger_entry(self):
        live = self.home / ".codex" / "sessions" / "2026" / "02" / "01" / "rollout-2026-02-01T00-00-00-c.jsonl"
        write_jsonl(live, [codex_row(100, 20, 100, 20)])

        before = self.run_main()
        archived = self.home / ".codex" / "archived_sessions" / live.name
        archived.parent.mkdir(parents=True)
        os.rename(live, archived)
        after = self.run_main()

        self.assertIn("codex 100/80", before)
        self.assertEqual(before, after)
        self.assertEqual(list(json.loads(self.ledger.read_text())["codex"]), [live.name])

    def test_claude_dedupes_across_files(self):
        shared = claude_row("msg_1", "req_1", "2026-08-02T10:00:00.000Z", 10, 20, 30, 40)
        write_jsonl(self.home / ".claude" / "projects" / "p1" / "a.jsonl", [shared])
        write_jsonl(
            self.home / ".claude" / "projects" / "p2" / "b.jsonl",
            [shared, claude_row("msg_2", "req_2", "2026-08-03T10:00:00.000Z", 1, 2, 3, 4)],
        )

        claude = MODULE.scan_claude(str(self.home))

        self.assertEqual(claude, {
            "2026-08-02": {"all": 100, "fresh": 60},
            "2026-08-03": {"all": 10, "fresh": 6},
        })

    def test_stats_cache_is_frozen_and_excludes_covered_days(self):
        stats = self.home / ".claude" / "stats-cache.json"
        stats.parent.mkdir(parents=True)
        stats.write_text(json.dumps({
            "firstSessionDate": "2026-01-31T23:50:12.135Z",
            "lastComputedDate": "2026-07-20",
            "modelUsage": {
                "m1": {"inputTokens": 100, "outputTokens": 50, "cacheReadInputTokens": 1000,
                       "cacheCreationInputTokens": 200, "costUSD": 5, "contextWindow": 200000},
            },
        }))
        write_jsonl(self.home / ".claude" / "projects" / "p" / "s.jsonl", [
            claude_row("m_old", "r_old", "2026-07-20T09:00:00.000Z", 1, 1, 1, 1),
            claude_row("m_new", "r_new", "2026-07-21T09:00:00.000Z", 5, 5, 5, 5),
        ])

        first_run = self.run_main()
        stats.write_text(json.dumps({"lastComputedDate": "2026-09-01", "modelUsage": {
            "m1": {"inputTokens": 999999, "cacheReadInputTokens": 0}}}))
        second_run = self.run_main()

        ledger = json.loads(self.ledger.read_text())
        self.assertEqual(ledger["stats_cache"],
                         {"through": "2026-07-20", "since": "2026-01-31", "all": 1350, "fresh": 350})
        self.assertEqual(first_run, second_run)
        self.assertIn("stats_cache 1350/350", first_run)
        self.assertIn("claude 20/15", first_run)
        self.assertIn("total 1370/365 since 2026-01-31", first_run)

    def test_ledger_never_goes_down_when_transcripts_disappear(self):
        transcript = self.home / ".claude" / "projects" / "p" / "old.jsonl"
        write_jsonl(transcript, [claude_row("m1", "r1", "2026-08-01T00:00:00.000Z", 100, 100, 100, 100)])
        write_jsonl(self.home / ".claude" / "projects" / "p" / "new.jsonl",
                    [claude_row("m2", "r2", "2026-09-01T00:00:00.000Z", 1, 1, 1, 1)])

        before = self.run_main()
        os.remove(transcript)
        after = self.run_main()

        self.assertIn("claude 404/303", before)
        self.assertEqual(before, after)
        ledger = json.loads(self.ledger.read_text())
        self.assertEqual(ledger["claude"]["2026-08-01"], {"all": 400, "fresh": 300})

    def write_seed_fixture(self):
        (self.home / ".claude").mkdir()
        (self.home / ".claude" / "stats-cache.json").write_text(json.dumps({
            "firstSessionDate": "2026-01-31T00:00:00.000Z",
            "lastComputedDate": "2026-07-20",
            "modelUsage": {"m1": {"inputTokens": 100, "cacheReadInputTokens": 1000}},
        }))
        write_jsonl(self.home / ".claude" / "projects" / "p" / "s.jsonl", [
            claude_row("m_seed_day", "r1", "2026-09-29T09:00:00.000Z", 1, 1, 1, 1),
            claude_row("m_after", "r2", "2026-09-30T09:00:00.000Z", 5, 5, 5, 5),
        ])
        sessions = self.home / ".codex" / "sessions"
        write_jsonl(sessions / "2026" / "09" / "28" / "rollout-a.jsonl", [codex_row(30, 10, 30, 10)])
        write_jsonl(sessions / "2026" / "10" / "01" / "rollout-b.jsonl", [codex_row(7, 2, 7, 2)])

    def compute(self, published):
        return MODULE.compute(str(self.home), str(self.ledger), published)

    def test_rebuilt_ledger_starts_from_the_published_total(self):
        self.write_seed_fixture()
        published = {"total": 5000, "fresh": 900, "since": "2025-12-26", "updated": "2026-09-29T20:16:22Z"}

        sources, totals, since = self.compute(published)

        # Only usage after the published day adds on: claude 2026-09-30 and codex 2026-10-01
        self.assertEqual(sources["published"], {"all": 5000, "fresh": 900})
        self.assertNotIn("stats_cache", sources)
        self.assertEqual(sources["claude"], {"all": 20, "fresh": 15})
        self.assertEqual(sources["codex"], {"all": 7, "fresh": 5})
        self.assertEqual(totals["all"], 5027)
        self.assertEqual(totals["fresh"], 920)
        self.assertEqual(since, "2025-12-26")
        # The seed is frozen; a later, larger published total does not replace it
        again = self.compute({**published, "total": 10 ** 9})
        self.assertEqual(again, (sources, totals, since))

    def test_ledger_at_or_above_the_published_total_is_not_seeded(self):
        self.write_seed_fixture()
        published = {"total": 1000, "fresh": 1, "since": "2025-12-26", "updated": "2026-09-29T20:16:22Z"}

        _, totals, _ = self.compute(published)

        self.assertEqual(totals["all"], 1100 + 4 + 20 + 30 + 7)
        self.assertEqual(totals["fresh"], 100 + 3 + 15 + 20 + 5)
        self.assertNotIn("published", json.loads(self.ledger.read_text()))

    def test_output_json_shape(self):
        write_jsonl(self.home / ".codex" / "sessions" / "2025" / "12" / "26" / "rollout-x.jsonl",
                    [codex_row(30, 10, 30, 10)])
        write_jsonl(self.home / ".claude" / "projects" / "p" / "s.jsonl",
                    [claude_row("m", "r", "2026-08-01T00:00:00.000Z", 1, 2, 3, 4)])
        out_path = Path(self.tmp.name) / "out" / "tokens.json"

        self.run_main("--write", str(out_path))

        text = out_path.read_text()
        self.assertTrue(text.endswith("}\n"))
        self.assertEqual(text, json.dumps(json.loads(text), indent=2) + "\n")
        data = json.loads(text)
        self.assertEqual(list(data), ["total", "fresh", "since", "updated", "breakdown"])
        self.assertEqual(data["breakdown"]["codex"]["total_tokens"], 30)
        self.assertEqual(data["total"], 40)
        self.assertEqual(data["fresh"], 26)
        self.assertEqual(data["since"], "2025-12-26")
        self.assertRegex(data["updated"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

    def test_default_ledger_lives_under_home(self):
        out = io.StringIO()
        with redirect_stdout(out):
            MODULE.main(["--home", str(self.home)])

        expected = self.home / "Library" / "Application Support" / "token-spend" / "ledger.json"
        self.assertTrue(expected.exists())
        self.assertIn("total 0/0 since None", out.getvalue())

    def test_codex_breakdown_preserves_input_output_and_reasoning(self):
        write_jsonl(
            self.home / ".codex" / "sessions" / "2026" / "10" / "26" / "rollout-breakdown.jsonl",
            [
                {"payload": {"info": {
                    "total_token_usage": {"total_tokens": 100, "cached_input_tokens": 20,
                                            "input_tokens": 70, "output_tokens": 30,
                                            "reasoning_output_tokens": 10},
                    "last_token_usage": {"total_tokens": 0, "cached_input_tokens": 0,
                                          "input_tokens": 0, "output_tokens": 0,
                                          "reasoning_output_tokens": 0},
                }}},
                {"payload": {"info": {
                    "total_token_usage": {"total_tokens": 280, "cached_input_tokens": 60,
                                            "input_tokens": 190, "output_tokens": 90,
                                            "reasoning_output_tokens": 30},
                    "last_token_usage": {"total_tokens": 100, "cached_input_tokens": 20,
                                          "input_tokens": 70, "output_tokens": 30,
                                          "reasoning_output_tokens": 10},
                }}},
            ],
        )
        totals = self.compute(None)[1]
        self.assertEqual(totals["breakdown"]["codex"], {
            "total_tokens": 180,
            "cached_input_tokens": 40,
            "input_tokens": 120,
            "output_tokens": 60,
            "reasoning_output_tokens": 20,
        })


def _varint(n):
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def usage_blob(inp, out, reasoning=50, flat=1020):
    """gen_metadata blob: field 5 input, field 2 output, field 3 reasoning, field 1 flat prefix."""
    def field_varint(num, val):
        return _varint((num << 3) | 0) + _varint(val)

    def field_bytes(num, payload):
        return _varint((num << 3) | 2) + _varint(len(payload)) + payload

    usage = field_varint(5, inp) + field_varint(2, out) + field_varint(3, reasoning) + field_varint(1, flat)
    return field_bytes(1, field_bytes(4, usage))


def write_cursor_db(home, rows):
    path = home / "Library" / "Application Support" / "Cursor" / "User" / "globalStorage" / "state.vscdb"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE cursorDiskKV (key TEXT UNIQUE, value BLOB)")
    con.executemany("INSERT INTO cursorDiskKV VALUES (?, ?)", rows)
    con.commit()
    con.close()


def write_antigravity_db(home, name, blobs):
    path = home / ".gemini" / "antigravity-ide" / "conversations" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE gen_metadata (idx INTEGER, data BLOB)")
    con.executemany("INSERT INTO gen_metadata VALUES (?, ?)", list(enumerate(blobs)))
    con.commit()
    con.close()
    return path


class ExtraSourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name) / "home"
        self.home.mkdir()
        self.ledger = Path(self.tmp.name) / "ledger.json"

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *extra):
        out = io.StringIO()
        with redirect_stdout(out):
            MODULE.main(["--home", str(self.home), "--ledger", str(self.ledger), *extra])
        return out.getvalue()

    def test_cursor_sums_a_conversation_and_skips_junk(self):
        write_cursor_db(self.home, [
            ("bubbleId:composer-a:b1", json.dumps({
                "createdAt": "2026-01-05T01:00:00.000Z",
                "tokenCount": {"inputTokens": 10, "outputTokens": 5},
                "text": "secret",
            })),
            ("bubbleId:composer-a:b2", json.dumps({
                "createdAt": "2026-01-02T01:00:00.000Z",
                "tokenCount": {"inputTokens": 3, "outputTokens": 1},
            })),
            ("bubbleId:composer-b:b3", json.dumps({
                "createdAt": "2026-02-01T01:00:00.000Z",
                "tokenCount": {"inputTokens": 7, "outputTokens": 0},
            })),
            ("bubbleId:composer-c:bad", b"not-json"),
            ("bubbleId:composer-d:zero", json.dumps({"tokenCount": {"inputTokens": 0, "outputTokens": 0}})),
        ])

        got = MODULE.scan_cursor(str(self.home))

        self.assertEqual(got["composer-a"], {"all": 19, "fresh": 19, "day": "2026-01-02"})
        self.assertEqual(got["composer-b"], {"all": 7, "fresh": 7, "day": "2026-02-01"})
        self.assertNotIn("composer-c", got)
        self.assertNotIn("composer-d", got)

    def test_cursor_ledger_keeps_the_larger_conversation_total(self):
        write_cursor_db(self.home, [
            ("bubbleId:composer-a:b1", json.dumps({
                "createdAt": "2026-01-02T01:00:00.000Z",
                "tokenCount": {"inputTokens": 10, "outputTokens": 9},
            })),
        ])
        before = self.run_main()
        write_cursor_db(self.home, [
            ("bubbleId:composer-a:b1", json.dumps({
                "createdAt": "2026-01-02T01:00:00.000Z",
                "tokenCount": {"inputTokens": 1, "outputTokens": 1},
            })),
        ])
        after = self.run_main()

        self.assertIn("cursor 19/19", before)
        self.assertEqual(before, after)
        ledger = json.loads(self.ledger.read_text())
        self.assertEqual(ledger["cursor"]["composer-a"], {"all": 19, "fresh": 19, "day": "2026-01-02"})

    def test_cursor_bubble_cache_reads_count_in_all_not_fresh(self):
        write_cursor_db(self.home, [
            ("bubbleId:composer-a:b1", json.dumps({
                "createdAt": "2026-10-01T01:00:00.000Z",
                "tokenCount": {
                    "inputTokens": 10, "outputTokens": 5,
                    "cacheReadTokens": 40, "cacheWriteTokens": 2,
                },
            })),
        ])
        got = MODULE.scan_cursor(str(self.home))
        self.assertEqual(got["composer-a"], {"all": 57, "fresh": 17, "day": "2026-10-01"})

    def test_cursor_dashboard_fills_zero_bubbles_and_keeps_larger_legacy(self):
        write_cursor_db(self.home, [
            ("bubbleId:legacy:b1", json.dumps({
                "createdAt": "2026-01-02T01:00:00.000Z",
                "tokenCount": {"inputTokens": 100, "outputTokens": 50},
            })),
            ("bubbleId:new-chat:b1", json.dumps({
                "createdAt": "2026-10-13T01:00:00.000Z",
                "tokenCount": {"inputTokens": 0, "outputTokens": 0},
            })),
        ])
        path = self.home / "Library" / "Application Support" / "Cursor" / "User" / "globalStorage" / "state.vscdb"
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE ItemTable (key TEXT UNIQUE, value BLOB)")
        con.execute("INSERT INTO ItemTable VALUES (?, ?)", ("cursorAuth/accessToken", "fake-token"))
        con.commit()
        con.close()

        events = {
            "usageEventsDisplay": [
                {
                    "timestamp": "1760400000000",
                    "model": "grok-4.6",
                    "kind": "USAGE",
                    "conversationId": "new-chat",
                    "tokenUsage": {
                        "inputTokens": 20, "outputTokens": 8,
                        "cacheReadTokens": 100, "cacheWriteTokens": 4,
                    },
                },
                {
                    "timestamp": "1760400001000",
                    "model": "grok-4.6",
                    "kind": "USAGE_NOT_CHARGED",
                    "conversationId": "new-chat",
                    "tokenUsage": {"inputTokens": 999, "outputTokens": 999},
                },
                {
                    "timestamp": "1760400002000",
                    "model": "grok-4.6",
                    "kind": "USAGE",
                    "conversationId": "legacy",
                    "tokenUsage": {"inputTokens": 1, "outputTokens": 1},
                },
            ]
        }

        with mock.patch.object(MODULE, "_http_json_post", return_value=events):
            got = MODULE.scan_cursor(str(self.home))

        # all counts the 100 cache reads, fresh does not: 20 + 8 + 4 (+ 100).
        self.assertEqual(got["new-chat"]["all"], 132)
        self.assertEqual(got["new-chat"]["fresh"], 32)
        self.assertEqual(got["legacy"], {"all": 150, "fresh": 150, "day": "2026-01-02"})

    def test_cursor_dashboard_failure_keeps_bubble_totals(self):
        write_cursor_db(self.home, [
            ("bubbleId:composer-a:b1", json.dumps({
                "createdAt": "2026-01-02T01:00:00.000Z",
                "tokenCount": {"inputTokens": 10, "outputTokens": 9},
            })),
        ])
        path = self.home / "Library" / "Application Support" / "Cursor" / "User" / "globalStorage" / "state.vscdb"
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE ItemTable (key TEXT UNIQUE, value BLOB)")
        con.execute("INSERT INTO ItemTable VALUES (?, ?)", ("cursorAuth/accessToken", "fake-token"))
        con.commit()
        con.close()

        with mock.patch.object(MODULE, "_http_json_post", side_effect=OSError("offline")):
            got = MODULE.scan_cursor(str(self.home))
        self.assertEqual(got["composer-a"], {"all": 19, "fresh": 19, "day": "2026-01-02"})

    def test_cursor_dashboard_duplicate_pages_count_once(self):
        write_cursor_db(self.home, [])
        path = self.home / "Library" / "Application Support" / "Cursor" / "User" / "globalStorage" / "state.vscdb"
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE ItemTable (key TEXT UNIQUE, value BLOB)")
        con.execute("INSERT INTO ItemTable VALUES (?, ?)", ("cursorAuth/accessToken", "fake-token"))
        con.commit()
        con.close()
        events = {
            "usageEventsDisplay": [
                {
                    "timestamp": "1760400000000",
                    "kind": "USAGE",
                    "conversationId": "dup",
                    "tokenUsage": {"inputTokens": 10, "outputTokens": 5},
                },
                {
                    "timestamp": "1760400000001",
                    "kind": "USAGE",
                    "conversationId": "dup",
                    "tokenUsage": {"inputTokens": 1, "outputTokens": 1},
                },
            ]
        }
        with mock.patch.object(MODULE, "CURSOR_USAGE_PAGE", 2), mock.patch.object(
            MODULE, "MAX_CURSOR_USAGE_PAGES", 5
        ), mock.patch.object(MODULE, "_http_json_post", return_value=events):
            got = MODULE.scan_cursor(str(self.home))
        self.assertEqual(got["dup"]["all"], 17)
        self.assertEqual(got["dup"]["fresh"], 17)

    def test_cursor_env_token_works_without_a_local_db(self):
        events = {
            "usageEventsDisplay": [{
                "timestamp": "1760400000000",
                "kind": "USAGE",
                "conversationId": "ci",
                "tokenUsage": {"inputTokens": 4, "outputTokens": 6, "cacheWriteTokens": 1},
            }]
        }
        with mock.patch.dict(os.environ, {"CURSOR_TOKEN": "fake-token"}), mock.patch.object(
            MODULE, "_http_json_post", return_value=events
        ):
            got = MODULE.scan_cursor(str(self.home))
        self.assertEqual(got["ci"], {"all": 11, "fresh": 11, "day": "2025-10-14"})

    def test_actions_bump_adds_only_events_after_updated(self):
        path = Path(self.tmp.name) / "tokens.json"
        path.write_text(json.dumps({
            "total": 100, "fresh": 80, "since": "2025-10-25", "updated": "2026-10-13T19:45:34Z",
        }))
        events = {
            "usageEventsDisplay": [{
                "timestamp": "1760384735000",
                "kind": "USAGE",
                "conversationId": "late",
                "tokenUsage": {"inputTokens": 3, "outputTokens": 2},
            }]
        }
        with mock.patch.object(MODULE, "_http_json_post", return_value=events) as post:
            out, changed = MODULE.bump_tokens_from_dashboard(str(path), "fake-token")
        self.assertTrue(changed)
        self.assertEqual(out["total"], 105)
        self.assertEqual(out["fresh"], 85)
        start = post.call_args[0][2]["startDate"]
        self.assertGreater(int(start), MODULE._iso_to_ms("2026-10-13T19:45:34Z"))

    def test_crsr_key_exchanges_before_dashboard(self):
        events = {
            "usageEventsDisplay": [{
                "timestamp": "1760400000000",
                "kind": "USAGE",
                "conversationId": "ex",
                "tokenUsage": {"inputTokens": 2, "outputTokens": 3},
            }]
        }
        calls = []

        def fake_post(url, headers, payload):
            calls.append(url)
            if "exchange_user_api_key" in url:
                return {"accessToken": "jwt-from-exchange"}
            return events

        with mock.patch.object(MODULE, "_http_json_post", side_effect=fake_post):
            got = MODULE._scan_cursor_dashboard("crsr_testkey")
        self.assertEqual(got["ex"]["all"], 5)
        self.assertIn("exchange_user_api_key", calls[0])
        self.assertGreaterEqual(len(calls), 2)

    def test_actions_write_skips_when_cursor_token_missing(self):
        path = Path(self.tmp.name) / "tokens.json"
        path.write_text(json.dumps({
            "total": 100, "fresh": 80, "since": "2025-10-25", "updated": "2026-10-13T19:45:34Z",
        }))
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}, clear=False):
            os.environ.pop("CURSOR_TOKEN", None)
            os.environ.pop("CURSOR_SESSION_TOKEN", None)
            out = self.run_main("--write", str(path))
        self.assertIn("CURSOR_TOKEN unset", out)
        self.assertEqual(json.loads(path.read_text())["total"], 100)

    def test_antigravity_sums_reported_fields_and_ignores_the_rest(self):
        write_antigravity_db(self.home, "sess.db", [usage_blob(100, 40), usage_blob(7, 3), b"\xff\xff"])
        empty = self.home / ".gemini" / "antigravity" / "conversations" / "notes.db"
        empty.parent.mkdir(parents=True)
        con = sqlite3.connect(empty)
        con.execute("CREATE TABLE steps (idx INTEGER)")
        con.commit()
        con.close()

        got = MODULE.scan_antigravity(str(self.home))

        self.assertEqual(set(got), {"sess"})
        self.assertEqual(got["sess"]["all"], 150)
        self.assertEqual(got["sess"]["fresh"], 150)
        self.assertRegex(got["sess"]["day"], r"^\d{4}-\d{2}-\d{2}$")

    def test_antigravity_ledger_keeps_the_larger_session_total(self):
        write_antigravity_db(self.home, "sess.db", [usage_blob(100, 40), usage_blob(7, 3)])
        before = self.run_main()
        write_antigravity_db(self.home, "sess.db", [usage_blob(7, 3)])
        after = self.run_main()

        self.assertIn("antigravity 150/150", before)
        self.assertEqual(before, after)
        ledger = json.loads(self.ledger.read_text())
        self.assertEqual(ledger["antigravity"]["sess"]["all"], 150)
        self.assertEqual(ledger["antigravity"]["sess"]["fresh"], 150)


class GrokTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name) / "home"
        self.home.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def write_usage(self, sid, usage, meta=None):
        d = self.home / ".grok" / "agent-host" / "sessions" / sid
        d.mkdir(parents=True)
        (d / "usage.json").write_text(json.dumps(usage))
        if meta is not None:
            (d / "meta.json").write_text(json.dumps(meta))
        return d

    def test_missing_tree_is_empty(self):
        self.assertEqual(MODULE.scan_grok(str(self.home)), {})

    def test_cache_inclusive_input_is_not_double_counted(self):
        # inputTokens (500) already covers cachedReadTokens (400).
        self.write_usage("s1", {
            "inputTokens": 500, "outputTokens": 60,
            "cachedReadTokens": 400, "cacheCreationTokens": 10,
        }, meta={"createdAt": "2026-03-04T05:06:07Z"})
        got = MODULE.scan_grok(str(self.home))
        self.assertEqual(got["s1"], {"all": 570, "fresh": 170, "day": "2026-03-04"})

    def test_cache_exclusive_input_is_added(self):
        # inputTokens (20) is smaller than the cache reads, so it excludes them.
        self.write_usage("s2", {
            "inputTokens": 20, "outputTokens": 5, "cachedReadTokens": 300,
        }, meta={"createdAt": "2026-03-05T00:00:00Z"})
        got = MODULE.scan_grok(str(self.home))
        self.assertEqual(got["s2"], {"all": 325, "fresh": 25, "day": "2026-03-05"})

    def test_session_block_wins_over_per_model_blocks(self):
        self.write_usage("s3", {
            "session": {"inputTokens": 100, "outputTokens": 10},
            "models": {"grok-4": {"inputTokens": 90, "outputTokens": 9}},
        }, meta={"createdAt": "2026-03-06T00:00:00Z"})
        got = MODULE.scan_grok(str(self.home))
        self.assertEqual(got["s3"]["all"], 110)

    def test_per_model_blocks_are_summed_when_no_session_block(self):
        self.write_usage("s4", {
            "models": {
                "grok-4": {"inputTokens": 10, "outputTokens": 1},
                "grok-4-fast": {"inputTokens": 20, "outputTokens": 2},
            },
        }, meta={"createdAt": "2026-03-07T00:00:00Z"})
        got = MODULE.scan_grok(str(self.home))
        self.assertEqual(got["s4"]["all"], 33)

    def test_zero_and_broken_sessions_are_skipped(self):
        self.write_usage("zero", {"inputTokens": 0, "outputTokens": 0})
        bad = self.home / ".grok" / "agent-host" / "sessions" / "bad"
        bad.mkdir(parents=True)
        (bad / "usage.json").write_text("{not json")
        self.assertEqual(MODULE.scan_grok(str(self.home)), {})

    def test_legacy_updates_jsonl_uses_high_water_mark(self):
        d = self.home / ".grok" / "sessions" / "wsA" / "old1"
        d.mkdir(parents=True)
        write_jsonl(d / "updates.jsonl", [
            {"params": {"update": {"usage": {"inputTokens": 5, "outputTokens": 1}}}},
            {"params": {"update": {"usage": {"inputTokens": 40, "outputTokens": 9}}}},
            {"params": {"update": {"usage": {"inputTokens": 30, "outputTokens": 4}}}},
        ])
        got = MODULE.scan_grok(str(self.home))
        self.assertEqual(got["old1"]["all"], 49)

    def test_agent_host_session_wins_over_legacy_duplicate(self):
        self.write_usage("dup", {"inputTokens": 100, "outputTokens": 0})
        d = self.home / ".grok" / "sessions" / "wsA" / "dup"
        d.mkdir(parents=True)
        write_jsonl(d / "updates.jsonl", [
            {"params": {"update": {"usage": {"inputTokens": 7, "outputTokens": 0}}}},
        ])
        got = MODULE.scan_grok(str(self.home))
        self.assertEqual(len(got), 1)
        self.assertEqual(got["dup"]["all"], 100)

    def test_grok_home_env_overrides_tree(self):
        other = Path(self.tmp.name) / "elsewhere"
        d = other / "agent-host" / "sessions" / "env1"
        d.mkdir(parents=True)
        (d / "usage.json").write_text(json.dumps({"inputTokens": 11, "outputTokens": 1}))
        with mock.patch.dict(os.environ, {"GROK_HOME": str(other)}):
            got = MODULE.scan_grok(str(self.home))
        self.assertEqual(got["env1"]["all"], 12)

    def test_grok_totals_reach_the_summary(self):
        self.write_usage("s1", {"inputTokens": 1000, "outputTokens": 200},
                         meta={"createdAt": "2026-03-04T00:00:00Z"})
        ledger = Path(self.tmp.name) / "ledger.json"
        sources, totals, _ = MODULE.compute(str(self.home), str(ledger))
        self.assertEqual(sources["grok"], {"all": 1200, "fresh": 1200})
        self.assertEqual(totals["all"], 1200)


class UploadTests(unittest.TestCase):
    def run_upload(self, remote_total, local_total):
        remote = {"total": remote_total, "fresh": 1, "since": "2025-12-26", "updated": "x"}
        got = SimpleNamespace(returncode=0, stderr="", stdout=json.dumps({
            "sha": "abc", "content": base64.b64encode(json.dumps(remote).encode()).decode()}))
        put = SimpleNamespace(returncode=0, stderr="", stdout="{}")
        calls = []

        def fake_gh_api(gh, args, body=None):
            calls.append(args)
            return got if len(calls) == 1 else put

        local = {"total": local_total, "fresh": 1, "since": "2025-12-26", "updated": "y"}
        out = io.StringIO()
        with mock.patch.object(MODULE, "gh_api", side_effect=fake_gh_api), redirect_stdout(out):
            MODULE.upload("gh", MODULE.fetch_published("gh"), local)
        return calls, out.getvalue()

    def test_skips_a_total_that_would_lower_the_published_one(self):
        for local_total in (99, 100):
            calls, out = self.run_upload(remote_total=100, local_total=local_total)
            self.assertEqual(len(calls), 1, local_total)
            self.assertIn("skipping upload", out)

    def test_uploads_a_higher_total(self):
        calls, out = self.run_upload(remote_total=100, local_total=101)
        self.assertEqual(calls[1][:2], ["-X", "PUT"])
        self.assertIn("uploaded data/tokens.json to main", out)

    def test_missing_remote_file_skips_upload(self):
        missing = SimpleNamespace(returncode=1, stderr="gh: Not Found (HTTP 404)", stdout="")
        out = io.StringIO()
        with mock.patch.object(MODULE, "gh_api", return_value=missing) as gh_api, redirect_stdout(out):
            MODULE.upload("gh", MODULE.fetch_published("gh"), {"total": 1})
        self.assertEqual(gh_api.call_count, 1)
        self.assertIn("is not on main yet", out.getvalue())


class CursorAuthTests(unittest.TestCase):
    SIGN_IN = b"<!doctype html>\n<html><head><title>Signing in to Cursor</title></head></html>"

    def fake_resp(self, raw, ctype):
        class R:
            headers = {"content-type": ctype}
            def read(self_inner): return raw
            def __enter__(self_inner): return self_inner
            def __exit__(self_inner, *a): return False
        return R()

    def test_sign_in_page_on_200_raises_auth_error(self):
        with mock.patch.object(MODULE.urllib.request, "urlopen",
                               return_value=self.fake_resp(self.SIGN_IN, "text/html; charset=utf-8")):
            with self.assertRaises(MODULE.CursorAuthError):
                MODULE._http_json_post("https://x", {}, {})

    def test_non_json_non_html_still_raises_value_error(self):
        # Garbage that is not a sign-in page is a server blip, not an auth failure.
        with mock.patch.object(MODULE.urllib.request, "urlopen",
                               return_value=self.fake_resp(b"\x00\x01garbage", "application/json")):
            with self.assertRaises(ValueError):
                MODULE._http_json_post("https://x", {}, {})
        self.assertFalse(issubclass(MODULE.CursorAuthError, ValueError))

    def test_valid_json_is_returned(self):
        with mock.patch.object(MODULE.urllib.request, "urlopen",
                               return_value=self.fake_resp(b'{"a": 1}', "application/json")):
            self.assertEqual(MODULE._http_json_post("https://x", {}, {}), {"a": 1})

    def test_auth_failure_prints_loud_distinct_warning(self):
        out = io.StringIO()
        with mock.patch.object(MODULE, "_http_json_post",
                               side_effect=MODULE.CursorAuthError("server returned the sign-in page")), \
             redirect_stdout(out):
            got = MODULE._scan_cursor_dashboard("cursor-safe-abc123")
        text = out.getvalue()
        self.assertEqual(got, {})
        self.assertIn("AUTH FAILED", text)
        self.assertIn("CURSOR_TOKEN", text)
        # The shape hint fires for a token with no user-id prefix.
        self.assertIn("no user-id prefix", text)
        self.assertNotIn("dashboard skipped", text)

    def make_db(self, home, stored_token):
        d = home / "Library" / "Application Support" / "Cursor" / "User" / "globalStorage"
        d.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(d / "state.vscdb")
        con.execute("CREATE TABLE ItemTable (key TEXT UNIQUE, value BLOB)")
        con.execute("INSERT INTO ItemTable VALUES (?, ?)", ("cursorAuth/accessToken", stored_token))
        con.execute("CREATE TABLE cursorDiskKV (key TEXT UNIQUE, value BLOB)")
        con.commit()
        con.close()

    def test_env_token_is_not_clobbered_by_stored_blob(self):
        # The regression: a Safe Storage blob in the DB overwrote a good CURSOR_TOKEN,
        # so every dashboard request went out with a credential no endpoint accepts.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name) / "home"
        home.mkdir()
        self.make_db(home, "cursor-safe-v1:AAAA")
        seen = []
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"CURSOR_TOKEN": "env-token"}), \
             mock.patch.object(MODULE, "_scan_cursor_dashboard",
                               side_effect=lambda t, *a, **k: seen.append(t) or {}), \
             redirect_stdout(out):
            MODULE.scan_cursor(str(home))
        self.assertEqual(seen, ["env-token"])
        # With a usable env token the stored blob is irrelevant, so no notice is due.
        self.assertNotIn("Safe Storage", out.getvalue())

    def test_usable_stored_token_is_still_used_without_env(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name) / "home"
        home.mkdir()
        self.make_db(home, "user_1::real-token")
        seen = []
        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch.object(MODULE, "_scan_cursor_dashboard",
                               side_effect=lambda t, *a, **k: seen.append(t) or {}):
            os.environ.pop("CURSOR_TOKEN", None)
            os.environ.pop("CURSOR_SESSION_TOKEN", None)
            MODULE.scan_cursor(str(home))
        self.assertEqual(seen, ["user_1::real-token"])

    def test_safe_storage_blob_is_never_sent_as_a_token(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name) / "home"
        home.mkdir()
        self.make_db(home, "cursor-safe-v1:AAAA")
        seen = []
        out = io.StringIO()
        with mock.patch.object(MODULE, "_scan_cursor_dashboard",
                               side_effect=lambda t, *a, **k: seen.append(t) or {}), \
             redirect_stdout(out):
            os.environ.pop("CURSOR_TOKEN", None)
            os.environ.pop("CURSOR_SESSION_TOKEN", None)
            MODULE.scan_cursor(str(home))
        # Empty token short-circuits the dashboard rather than sending the blob.
        self.assertTrue(all(not t for t in seen))
        self.assertFalse(any(str(t).startswith("cursor-safe-") for t in seen))

    def test_http_401_is_treated_as_auth(self):
        err = MODULE.urllib.error.HTTPError("https://x", 401, "no", {}, None)
        out = io.StringIO()
        with mock.patch.object(MODULE, "_http_json_post", side_effect=err), redirect_stdout(out):
            MODULE._scan_cursor_dashboard("user_1::tok")
        self.assertIn("AUTH FAILED", out.getvalue())

    def test_transient_failure_keeps_the_quiet_notice(self):
        err = MODULE.urllib.error.HTTPError("https://x", 503, "busy", {}, None)
        out = io.StringIO()
        with mock.patch.object(MODULE, "_http_json_post", side_effect=err), redirect_stdout(out):
            MODULE._scan_cursor_dashboard("user_1::tok")
        text = out.getvalue()
        self.assertIn("dashboard skipped: HTTP 503", text)
        self.assertNotIn("AUTH FAILED", text)


if __name__ == "__main__":
    unittest.main()
