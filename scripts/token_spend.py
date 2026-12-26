#!/usr/bin/env python3
"""Compute lifetime AI token spend from local Claude Code, Codex, Cursor, Antigravity and Grok logs.

Keeps a ledger in ~/Library/Application Support/token-spend/ledger.json that
only ever grows, and publishes aggregate totals (no log content) to
data/tokens.json. `--install` registers a launchd job that uploads every 6h;
`--uninstall` removes it. `--write PATH` writes the JSON locally instead.
The job runs a copy of this file, so rerun `--install` after editing it.
"""

import argparse
import base64
import glob
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

REPO = "Thesilentprogramer/Thesilentprogramer"
BRANCH = "main"
REMOTE_PATH = "data/tokens.json"
ENDPOINT = f"repos/{REPO}/contents/{REMOTE_PATH}"
LABEL = "com.thesilentprogramer.token-spend"
GH_FALLBACKS = ["/opt/homebrew/bin/gh", "/usr/local/bin/gh"]
SYSTEM_PYTHON = "/usr/bin/python3"
LEDGER_VERSION = 3
CODEX_FIELDS = ("total_tokens", "cached_input_tokens", "input_tokens", "output_tokens", "reasoning_output_tokens")
# Grok Build names its counters differently across builds; accept every spelling seen.
GROK_INPUT_KEYS = ("inputTokens", "input_tokens", "promptTokens", "prompt_tokens")
GROK_OUTPUT_KEYS = ("outputTokens", "output_tokens", "completionTokens", "completion_tokens")
GROK_CACHE_READ_KEYS = (
    "cachedReadTokens", "cached_read_tokens", "cacheReadTokens",
    "cache_read_tokens", "cachedInputTokens", "cached_input_tokens",
)
GROK_CACHE_WRITE_KEYS = (
    "cacheCreationTokens", "cache_creation_tokens", "cacheWriteTokens", "cache_write_tokens",
)
# Tried in order before falling back to copying a locked database.
CURSOR_RO_URIS = ("mode=ro", "mode=ro&nolock=1", "immutable=1")
CURSOR_COPY_HEADROOM = 256 << 20
GROK_SESSION_KEYS = ("session", "sessionUsage", "total", "totals", "usage")
GROK_MODEL_KEYS = ("models", "perModel", "modelUsage", "byModel")
CURSOR_USAGE_START_MS = "1761350400000"  # 2025-10-25, matches the first ledger day
CURSOR_USAGE_PAGE = 200
# The page loop stops early on a short or all-duplicate page, so this is only a
# runaway guard: 500 pages x 200 = 100k events of lifetime history.
MAX_CURSOR_USAGE_PAGES = 500


def support_dir(home):
    return os.path.join(home, "Library", "Application Support", "token-spend")


def read_json_lines(path, needle):
    """Yield parsed objects from the lines of path that contain needle."""
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if needle not in line:
                continue
            try:
                yield json.loads(line)
            except ValueError:
                continue


def scan_claude(home):
    """Per UTC day {all, fresh} from Claude Code transcripts, deduped on (message id, requestId)."""
    days = {}
    seen = set()
    pattern = os.path.join(home, ".claude", "projects", "**", "*.jsonl")
    for path in sorted(glob.glob(pattern, recursive=True)):
        for o in read_json_lines(path, '"usage"'):
            m = o.get("message")
            u = m.get("usage") if isinstance(m, dict) else None
            if not u:
                continue
            key = (m.get("id"), o.get("requestId"))
            if key in seen:
                continue
            seen.add(key)
            ts = o.get("timestamp")
            if not ts:
                continue
            cache_read = u.get("cache_read_input_tokens") or 0
            total = (
                (u.get("input_tokens") or 0)
                + (u.get("output_tokens") or 0)
                + (u.get("cache_creation_input_tokens") or 0)
                + cache_read
            )
            day = days.setdefault(ts[:10], {"all": 0, "fresh": 0})
            day["all"] += total
            day["fresh"] += total - cache_read
    return days


def codex_day(rel_path):
    m = re.search(r"(\d{4})/(\d{2})/(\d{2})/", rel_path)
    if m:
        return "-".join(m.groups())
    m = re.search(r"rollout-(\d{4}-\d{2}-\d{2})", os.path.basename(rel_path))
    return m.group(1) if m else None


def scan_codex_file(path):
    """Return token breakdown for the work added by this session file."""
    first = last = None
    for o in read_json_lines(path, "total_token_usage"):
        info = (o.get("payload") or {}).get("info") or {}
        t = info.get("total_token_usage")
        last_usage = info.get("last_token_usage") or {}
        if not t:
            continue
        if first is None:
            first = {k: (t.get(k) or 0) - (last_usage.get(k) or 0) for k in CODEX_FIELDS}
        last = t
    if last is None:
        return None
    delta = {k: (last.get(k) or 0) - first[k] for k in CODEX_FIELDS}
    return {
        **delta,
        "all": delta["total_tokens"],
        "fresh": delta["total_tokens"] - delta["cached_input_tokens"],
    }


def scan_codex(home):
    """Per session file {all, fresh, day}, keyed by file name.

    The name carries a UUID and survives the move from sessions/ to
    archived_sessions/, so an archived session keeps its single ledger entry.
    """
    root = os.path.join(home, ".codex")
    files = {}
    for sub in ("sessions", "archived_sessions"):
        pattern = os.path.join(root, sub, "**", "*.jsonl")
        for path in sorted(glob.glob(pattern, recursive=True)):
            counts = scan_codex_file(path)
            if counts is None:
                continue
            rel = os.path.relpath(path, root)
            files[os.path.basename(rel)] = {**counts, "day": codex_day(rel)}
    return files


def _token_pair(inp, out, cache_read=0, cache_write=0):
    """(all, fresh). fresh skips cache reads, same split Codex uses."""
    fresh = inp + out + cache_write
    return fresh + cache_read, fresh


def _bubble_usage(raw):
    """(all, fresh, day) from a Cursor bubble, or None. Skips rows that are not token records."""
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", "replace")
    else:
        text = raw or ""
    block = re.search(r'"tokenCount"\s*:\s*\{([^}]*)\}', text)
    if not block:
        return None
    body = block.group(1)

    def num(name):
        match = re.search(rf'"{name}"\s*:\s*(-?\d+)', body)
        return int(match.group(1)) if match else 0

    total, fresh = _token_pair(
        num("inputTokens"), num("outputTokens"), num("cacheReadTokens"), num("cacheWriteTokens")
    )
    if total <= 0:
        return None
    created = re.search(r'"createdAt"\s*:\s*"(\d{4}-\d{2}-\d{2})', text)
    return total, fresh, created.group(1) if created else None


def _cursor_user_id(token):
    decoded = urllib.parse.unquote(token)
    if "::" in decoded:
        return decoded.split("::", 1)[0]
    parts = decoded.split(".")
    if len(parts) != 3:
        return None
    pad = parts[1] + "=" * (-len(parts[1]) % 4)
    try:
        payload = json.loads(base64.urlsafe_b64decode(pad.encode()))
    except (ValueError, json.JSONDecodeError):
        return None
    match = re.search(r"user_[A-Za-z0-9]+", payload.get("sub") or "")
    return match.group(0) if match else None


def _ms_day(ts):
    try:
        return datetime.utcfromtimestamp(int(ts) / 1000).strftime("%Y-%m-%d")
    except (TypeError, ValueError, OSError, OverflowError):
        return None


CURSOR_SAFE_STORAGE_PREFIX = "cursor-safe-"


def _is_cursor_safe_storage(token):
    """Cursor may store its session as an encrypted blob rather than a usable token.

    Unwrapping needs the OS keyring key, which this script does not touch, so the
    blob is treated as absent instead of being sent to the API as a bearer token.
    """
    return bool(token) and token.startswith(CURSOR_SAFE_STORAGE_PREFIX)


class CursorAuthError(Exception):
    """The dashboard rejected our credentials, as opposed to failing transiently."""


def _looks_like_sign_in(raw, ctype):
    """True when a 200 body is Cursor's HTML sign-in page rather than JSON."""
    head = raw[:256].lstrip().lower()
    return "html" in ctype or head.startswith(b"<!doctype") or head.startswith(b"<html")


def _warn_cursor_auth(detail, token=None):
    """Loud, distinct notice: on auth failure no dashboard tokens are counted at all."""
    lines = [
        "cursor dashboard AUTH FAILED: %s" % detail,
        "  No dashboard usage was counted. Local bubbles alone undercount badly,",
        "  because current Cursor builds leave bubble tokenCount at 0.",
    ]
    if token and "::" not in urllib.parse.unquote(token) and not _cursor_user_id(token):
        lines.append("  The stored token carries no user-id prefix, so this Cursor build")
        lines.append("  likely no longer keeps a usable session token in state.vscdb.")
    lines.append("  Set CURSOR_TOKEN to a fresh dashboard session token to restore counting.")
    print("\n".join(lines))


def _http_json_post(url, headers, payload):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read()
        ctype = (resp.headers.get("content-type") or "").lower()
    try:
        return json.loads(raw.decode())
    except (ValueError, UnicodeDecodeError):
        # Cursor answers an expired cookie with 200 and a sign-in page, not 401, so a
        # non-JSON body here means stale auth rather than a transient server blip.
        if _looks_like_sign_in(raw, ctype):
            raise CursorAuthError("server returned the sign-in page")
        raise


def _cursor_env_token():
    return os.environ.get("CURSOR_TOKEN") or os.environ.get("CURSOR_SESSION_TOKEN") or ""


def _iso_to_ms(stamp):
    if not stamp:
        return None
    try:
        return int(datetime.strptime(stamp[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp() * 1000)
    except ValueError:
        return None


def _resolve_cursor_token(token):
    """User API keys (crsr_...) exchange for a short-lived dashboard access token."""
    if not token or not token.startswith("crsr_"):
        return token
    data = _http_json_post(
        "https://api2.cursor.sh/auth/exchange_user_api_key",
        {
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        {},
    )
    return data.get("accessToken") or token


def _scan_cursor_dashboard(token, start_ms=None):
    """Per conversation {all, fresh, day} from Cursor's usage dashboard.

    Current Cursor builds leave bubble tokenCount at 0. The billed events still
    exist on the account dashboard. Failures return {} so the bubble scan stands.
    """
    if not token:
        return {}
    original_token = token
    try:
        token = _resolve_cursor_token(token)
    except CursorAuthError as exc:
        _warn_cursor_auth(str(exc), original_token)
        return {}
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403):
            _warn_cursor_auth("HTTP %s exchanging the API key" % exc.code, original_token)
        else:
            print("cursor dashboard skipped: %s" % exc)
        return {}
    user_id = _cursor_user_id(token)
    cookie = token
    if "::" in cookie and "%3A%3A" not in cookie:
        cookie = cookie.replace("::", "%3A%3A")
    elif user_id and "::" not in token and "%3A%3A" not in token:
        cookie = user_id + "%3A%3A" + token
    end_ms = str(int(datetime.now(timezone.utc).timestamp() * 1000))
    dashboard_payload = {
        "startDate": start_ms or CURSOR_USAGE_START_MS,
        "endDate": end_ms,
        "pageSize": CURSOR_USAGE_PAGE,
    }
    # api2 wants a numeric account id, so the "user_..." string from the token is
    # rejected with HTTP 400. The Bearer token already scopes the query to one
    # account, so send no userId at all rather than the wrong kind of id.
    api2_payload = dict(dashboard_payload)
    attempts = (
        (
            "https://cursor.com/api/dashboard/get-filtered-usage-events",
            {
                "Cookie": "WorkosCursorSessionToken=" + cookie,
                "Accept": "application/json",
                "Content-Type": "application/json",
                "Origin": "https://cursor.com",
                "Referer": "https://cursor.com/dashboard",
            },
            dashboard_payload,
        ),
        (
            "https://api2.cursor.sh/aiserver.v1.DashboardService/GetFilteredUsageEvents",
            {
                "Authorization": "Bearer " + token.split("::")[-1].split("%3A%3A")[-1],
                "Content-Type": "application/json",
                "connect-protocol-version": "1",
            },
            api2_payload,
        ),
    )
    last_error = None
    auth_error = None
    for url, headers, payload in attempts:
        sessions = {}
        seen = set()
        try:
            for page in range(1, MAX_CURSOR_USAGE_PAGES + 1):
                body = dict(payload)
                body["page"] = page
                data = _http_json_post(url, headers, body)
                rows = data.get("usageEventsDisplay") or data.get("usage_events") or []
                if not rows:
                    break
                new_on_page = 0
                for index, event in enumerate(rows):
                    kind = event.get("kind") or ""
                    if kind.endswith("_NOT_CHARGED"):
                        continue
                    usage = event.get("tokenUsage") or event.get("token_usage") or {}
                    inp = int(usage.get("inputTokens") or usage.get("input_tokens") or 0)
                    out = int(usage.get("outputTokens") or usage.get("output_tokens") or 0)
                    cache_read = int(usage.get("cacheReadTokens") or usage.get("cache_read_tokens") or 0)
                    cache_write = int(usage.get("cacheWriteTokens") or usage.get("cache_write_tokens") or 0)
                    # Cache reads are real tokens and dominate agent traffic, so they
                    # belong in `all` exactly as they do for Claude, Codex and bubbles.
                    total, fresh = _token_pair(inp, out, cache_read, cache_write)
                    if total <= 0:
                        continue
                    stamp = event.get("timestamp")
                    cid = event.get("conversationId") or event.get("conversation_id") or "api:%s:%s:%s" % (
                        stamp, event.get("model") or "auto", index
                    )
                    event_key = (stamp, cid, kind, inp, out, cache_read, cache_write)
                    if event_key in seen:
                        continue
                    seen.add(event_key)
                    new_on_page += 1
                    day = _ms_day(stamp)
                    slot = sessions.setdefault(cid, {"all": 0, "fresh": 0, "day": day})
                    slot["all"] += total
                    slot["fresh"] += fresh
                    if day and (not slot["day"] or day < slot["day"]):
                        slot["day"] = day
                if new_on_page == 0 or len(rows) < CURSOR_USAGE_PAGE:
                    break
            if sessions:
                return sessions
            last_error = "empty"
        except CursorAuthError as exc:
            auth_error = last_error = str(exc)
        except urllib.error.HTTPError as exc:
            last_error = "HTTP %s" % exc.code
            if exc.code in (401, 403):
                auth_error = last_error
        except (urllib.error.URLError, TimeoutError, ValueError, OSError, json.JSONDecodeError) as exc:
            last_error = str(exc.reason) if isinstance(exc, urllib.error.URLError) else str(exc)
    # Auth is terminal and silently zeroes the richest source, so it gets its own notice.
    if auth_error:
        _warn_cursor_auth(auth_error, original_token)
    elif last_error:
        print("cursor dashboard skipped: %s" % last_error)
    return {}


def _open_sqlite_ro(path):
    """Read-only connection, preferring an in-place open over copying the database.

    A live Cursor DB is WAL-mode and multi-gigabyte, so a plain mode=ro open fails
    (it cannot create the -shm file) and the copy is a last resort. nolock and
    immutable read it where it lies; immutable may see a slightly stale snapshot,
    which is safe here because the ledger only ever keeps the larger count.
    """
    for flags in CURSOR_RO_URIS:
        try:
            con = sqlite3.connect(f"file:{path}?{flags}", uri=True)
            con.execute("SELECT count(*) FROM sqlite_master")
            return con, None
        except sqlite3.Error:
            continue
    need = os.path.getsize(path)
    free = shutil.disk_usage(tempfile.gettempdir()).free
    if free < need + CURSOR_COPY_HEADROOM:
        raise OSError(
            "cannot copy %d MiB database; %d MiB free" % (need >> 20, free >> 20)
        )
    fd, tmp = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    shutil.copyfile(path, tmp)
    con = sqlite3.connect(f"file:{tmp}?mode=ro", uri=True)
    return con, tmp


def _merge_session(sessions, cid, total, fresh, day):
    slot = sessions.get(cid)
    if slot is None:
        sessions[cid] = {"all": total, "fresh": fresh, "day": day}
        return
    if total > slot["all"]:
        slot["all"] = total
        slot["fresh"] = max(slot["fresh"], fresh)
        if day and (not slot["day"] or day < slot["day"]):
            slot["day"] = day
    else:
        slot["fresh"] = max(slot["fresh"], fresh)


def scan_cursor(home):
    """Per conversation {all, fresh, day} from bubbles, then the usage dashboard.

    Newer Cursor builds leave bubble tokenCount at 0. Dashboard events fill that gap.
    GitHub Actions has no local DB; CURSOR_TOKEN then drives the dashboard alone.
    A locked database yields {} so the upload job still runs.
    """
    path = os.path.join(home, "Library", "Application Support", "Cursor", "User", "globalStorage", "state.vscdb")
    sessions = {}
    token = _cursor_env_token()
    if os.path.isfile(path):
        tmp = None
        try:
            con, tmp = _open_sqlite_ro(path)
        except (OSError, sqlite3.Error) as exc:
            # No DB means no bubbles, and no auth token unless CURSOR_TOKEN is set,
            # so Cursor can contribute nothing at all. Say so rather than scan silently.
            print("cursor database unreadable: %s" % exc)
            con = None
            tmp = None
        if con is not None:
            try:
                try:
                    row = con.execute(
                        "SELECT value FROM ItemTable WHERE key = ?", ("cursorAuth/accessToken",)
                    ).fetchone()
                    if row and row[0] and not token:
                        # An explicit CURSOR_TOKEN always wins: the stored value is
                        # often a Safe Storage blob that no endpoint accepts, and
                        # letting it overwrite a good env token kills the scan.
                        stored = row[0].decode("utf-8", "replace") if isinstance(row[0], bytes) else row[0]
                        if _is_cursor_safe_storage(stored):
                            print(
                                "cursor: stored session is Safe Storage encrypted; "
                                "set CURSOR_TOKEN to read the dashboard"
                            )
                        else:
                            token = stored
                except sqlite3.Error:
                    pass
                try:
                    rows = con.execute("SELECT key, value FROM cursorDiskKV WHERE key LIKE 'bubbleId:%'")
                except sqlite3.Error:
                    rows = []
                for key, raw in rows:
                    parts = key.split(":")
                    if len(parts) < 3:
                        continue
                    usage = _bubble_usage(raw)
                    if not usage:
                        continue
                    total, fresh, day = usage
                    slot = sessions.setdefault(parts[1], {"all": 0, "fresh": 0, "day": day})
                    slot["all"] += total
                    slot["fresh"] += fresh
                    if day and (not slot["day"] or day < slot["day"]):
                        slot["day"] = day
            except (sqlite3.Error, OSError, ValueError):
                sessions = {}
            finally:
                con.close()
                if tmp:
                    os.remove(tmp)
    if token:
        for cid, counts in _scan_cursor_dashboard(token).items():
            _merge_session(sessions, cid, counts["all"], counts["fresh"], counts.get("day"))
    return sessions


def bump_tokens_from_dashboard(path, token, now=None):
    """Add Cursor events newer than path's `updated` stamp. Never lowers the file.

    Used on GitHub Actions, which has no Antigravity/Codex logs. A full rescan
    there would drop those totals. Incremental dashboard events keep the floor.
    """
    with open(path, encoding="utf-8") as fh:
        existing = json.load(fh)
    start = _iso_to_ms(existing.get("updated"))
    extra = _scan_cursor_dashboard(token, str(start + 1) if start is not None else None)
    add_all = sum(item["all"] for item in extra.values())
    add_fresh = sum(item["fresh"] for item in extra.values())
    if add_all <= 0:
        return existing, False
    now = now or datetime.now(timezone.utc)
    return {
        "total": int(existing["total"]) + add_all,
        "fresh": int(existing["fresh"]) + add_fresh,
        "since": existing.get("since"),
        "updated": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        **({"breakdown": existing["breakdown"]} if existing.get("breakdown") else {}),
    }, True


def _proto_fields(data, depth=0):
    """Protobuf wire fields as (number, wire, varint, nested-or-bytes), or None if the blob is junk."""
    if depth > 8 or not data:
        return None
    out = []
    i = 0
    n = len(data)

    def varint(at):
        val = shift = 0
        while at < n:
            byte = data[at]
            at += 1
            val |= (byte & 0x7F) << shift
            if byte < 128:
                return val, at
            shift += 7
            if shift > 63:
                return None
        return None

    while i < n:
        got = varint(i)
        if not got:
            return None
        tag, i = got
        number, wire = tag >> 3, tag & 7
        if number == 0:
            return None
        if wire == 0:
            got = varint(i)
            if not got:
                return None
            val, i = got
            out.append((number, 0, val, None))
        elif wire == 2:
            got = varint(i)
            if not got:
                return None
            length, i = got
            if i + length > n:
                return None
            blob = data[i:i + length]
            i += length
            nested = _proto_fields(blob, depth + 1)
            out.append((number, 2, None, nested if nested else blob))
        elif wire == 1:
            if i + 8 > n:
                return None
            i += 8
        elif wire == 5:
            if i + 4 > n:
                return None
            i += 4
        else:
            return None
    return out


def _antigravity_usage(blob):
    """(input, output) from a gen_metadata blob. Field 3 is reasoning inside field 2; field 1 is a flat prefix."""
    fields = _proto_fields(blob)
    if not fields:
        return None
    envelope = next((item for item in fields if item[0] == 1 and isinstance(item[3], list)), None)
    if not envelope:
        return None
    usage = next((item for item in envelope[3] if item[0] == 4 and isinstance(item[3], list)), None)
    if not usage:
        return None
    counts = {num: val for num, wire, val, _ in usage[3] if wire == 0}
    return counts.get(5, 0), counts.get(2, 0)


def _file_day(path):
    st = os.stat(path)
    birth = getattr(st, "st_birthtime", None) or st.st_mtime
    return datetime.fromtimestamp(birth, timezone.utc).strftime("%Y-%m-%d")


def scan_antigravity(home):
    """Per session db {all, fresh, day} from Antigravity's gen_metadata table.

    fresh equals all: these blobs have no cache-read field. Unreadable files are skipped.
    """
    roots = (
        ".gemini/antigravity-ide/conversations",
        ".gemini/antigravity/conversations",
        ".gemini/antigravity-cli/conversations",
    )
    sessions = {}
    for rel in roots:
        root = os.path.join(home, rel)
        if not os.path.isdir(root):
            continue
        for path in sorted(glob.glob(os.path.join(root, "*.db"))):
            try:
                con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            except sqlite3.Error:
                continue
            try:
                tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "gen_metadata" not in tables:
                    continue
                total = 0
                for (blob,) in con.execute("SELECT data FROM gen_metadata"):
                    usage = _antigravity_usage(blob or b"")
                    if not usage:
                        continue
                    total += usage[0] + usage[1]
                if total <= 0:
                    continue
                sessions[os.path.splitext(os.path.basename(path))[0]] = {
                    "all": total, "fresh": total, "day": _file_day(path),
                }
            except (sqlite3.Error, OSError, ValueError):
                continue
            finally:
                con.close()
    return sessions


def _grok_num(block, keys):
    for key in keys:
        value = block.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
    return 0


def _grok_counts(block):
    """(all, fresh) from one Grok usage block, or None when it holds no token fields.

    Builds disagree on whether inputTokens already covers cached reads. When input is
    large enough to contain them, treat it as inclusive so they are not counted twice;
    reasoning tokens are left alone because output is documented to already include them.
    """
    if not isinstance(block, dict):
        return None
    inp = _grok_num(block, GROK_INPUT_KEYS)
    out = _grok_num(block, GROK_OUTPUT_KEYS)
    cache_read = _grok_num(block, GROK_CACHE_READ_KEYS)
    cache_write = _grok_num(block, GROK_CACHE_WRITE_KEYS)
    if not (inp or out or cache_read or cache_write):
        return None
    if cache_read and inp >= cache_read:
        fresh = inp + out + cache_write - cache_read
        total = inp + out + cache_write
    else:
        total, fresh = _token_pair(inp, out, cache_read, cache_write)
    return (total, fresh) if total > 0 else None


def _grok_session_usage(obj):
    """(all, fresh) for a session: a session-level block wins over summed per-model blocks."""
    if not isinstance(obj, dict):
        return None
    for key in GROK_SESSION_KEYS:
        counts = _grok_counts(obj.get(key))
        if counts:
            return counts
    counts = _grok_counts(obj)
    if counts:
        return counts
    for key in GROK_MODEL_KEYS:
        block = obj.get(key)
        if not isinstance(block, dict):
            continue
        all_sum = fresh_sum = 0
        for value in block.values():
            part = _grok_counts(value)
            if part:
                all_sum += part[0]
                fresh_sum += part[1]
        if all_sum > 0:
            return all_sum, fresh_sum
    return None


def _grok_legacy_usage(path):
    """High-water mark from a legacy updates.jsonl, whose usage rows are cumulative."""
    best = None
    for o in read_json_lines(path, "usage"):
        block = ((o.get("params") or {}).get("update") or {}).get("usage")
        counts = _grok_session_usage(block) or _grok_session_usage(o.get("usage"))
        if counts and (best is None or counts[0] > best[0]):
            best = counts
    return best


def _grok_day(path):
    """UTC day for a session, from its meta.json when present, else the file itself."""
    meta = os.path.join(os.path.dirname(path), "meta.json")
    if os.path.isfile(meta):
        try:
            with open(meta, encoding="utf-8") as fh:
                data = json.load(fh)
            for key in ("createdAt", "created_at", "startedAt", "started_at", "timestamp"):
                value = data.get(key)
                if isinstance(value, str) and len(value) >= 10:
                    return value[:10]
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    return _ms_day(value if value > 1e11 else value * 1000)
        except (OSError, ValueError, AttributeError):
            pass
    try:
        return _file_day(path)
    except OSError:
        return None


def scan_grok(home):
    """Per session {all, fresh, day} from Grok Build logs.

    Current builds keep a snapshot at agent-host/sessions/<id>/usage.json; older ones
    keep a cumulative transcript at sessions/<workspace>/<id>/updates.jsonl. GROK_HOME
    moves the whole tree. Unreadable sessions are skipped, so a bad file costs one
    session rather than the run.
    """
    root = os.environ.get("GROK_HOME") or os.path.join(home, ".grok")
    if not os.path.isdir(root):
        return {}
    sessions = {}
    for path in sorted(glob.glob(os.path.join(root, "agent-host", "sessions", "*", "usage.json"))):
        try:
            with open(path, encoding="utf-8") as fh:
                counts = _grok_session_usage(json.load(fh))
        except (OSError, ValueError):
            continue
        if counts:
            sessions[os.path.basename(os.path.dirname(path))] = {
                "all": counts[0], "fresh": counts[1], "day": _grok_day(path),
            }
    for name in ("updates.jsonl", "chat_history.jsonl"):
        for path in sorted(glob.glob(os.path.join(root, "sessions", "*", "*", name))):
            sid = os.path.basename(os.path.dirname(path))
            if sid in sessions:
                continue
            try:
                counts = _grok_legacy_usage(path)
            except OSError:
                continue
            if counts:
                sessions[sid] = {"all": counts[0], "fresh": counts[1], "day": _grok_day(path)}
    return sessions


def scan_stats_cache(home):
    """Lump totals from ~/.claude/stats-cache.json, or None if it is missing."""
    path = os.path.join(home, ".claude", "stats-cache.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    total = cache_read = 0
    for counters in (data.get("modelUsage") or {}).values():
        for key, value in counters.items():
            # maxOutputTokens is a limit, not usage
            if key.endswith("Tokens") and not key.startswith("max") and isinstance(value, (int, float)) and not isinstance(value, bool):
                total += int(value)
                if key == "cacheReadInputTokens":
                    cache_read += int(value)
    return {
        "through": (data.get("lastComputedDate") or "")[:10],
        "since": (data.get("firstSessionDate") or "")[:10],
        "all": total,
        "fresh": total - cache_read,
    }


def load_ledger(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return {
        "version": LEDGER_VERSION, "stats_cache": None, "codex": {},
        "claude": {}, "cursor": {}, "antigravity": {}, "grok": {},
    }


def merge_counts(stored, fresh):
    """Per-field max so a source that shrank (deleted transcripts) never lowers the ledger."""
    for key, counts in fresh.items():
        current = stored.setdefault(key, {})
        for field, value in counts.items():
            if isinstance(value, (int, float)):
                current[field] = max(current.get(field, value), value)
            elif field not in current:
                current[field] = value


def update_ledger(ledger, claude, codex, stats_cache, cursor=None, antigravity=None, grok=None):
    # The stats cache is a frozen baseline: record it once and never touch it again.
    if ledger.get("stats_cache") is None and stats_cache is not None:
        ledger["stats_cache"] = stats_cache
    merge_counts(ledger.setdefault("claude", {}), claude)
    merge_counts(ledger.setdefault("codex", {}), codex)
    merge_counts(ledger.setdefault("cursor", {}), cursor or {})
    merge_counts(ledger.setdefault("antigravity", {}), antigravity or {})
    merge_counts(ledger.setdefault("grok", {}), grok or {})
    return ledger


def save_ledger(ledger, path):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix="ledger.", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(ledger, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def seed_from(published):
    """Frozen baseline from the published totals, or None if they are unusable."""
    total, fresh, updated = published.get("total"), published.get("fresh"), published.get("updated")
    if not (isinstance(total, int) and isinstance(fresh, int) and isinstance(updated, str) and len(updated) >= 10):
        return None
    return {"through": updated[:10], "since": published.get("since"), "all": total, "fresh": fresh}


def summarize(ledger):
    """Return (per-source {all, fresh}, overall {all, fresh}, earliest day)."""
    seed = ledger.get("published")
    # A published seed already covers every source up to its day, the stats cache included
    base = seed or ledger.get("stats_cache") or {}
    through = base.get("through") or ""
    sources = {
        "published" if seed else "stats_cache": {"all": base.get("all", 0), "fresh": base.get("fresh", 0)},
        "claude": {"all": 0, "fresh": 0},
        "codex": {"all": 0, "fresh": 0},
        "cursor": {"all": 0, "fresh": 0},
        "antigravity": {"all": 0, "fresh": 0},
        "grok": {"all": 0, "fresh": 0},
    }
    days = [base["since"]] if base.get("since") else []
    for day, counts in ledger.get("claude", {}).items():
        days.append(day)
        if day <= through:
            continue
        sources["claude"]["all"] += counts["all"]
        sources["claude"]["fresh"] += counts["fresh"]
    for counts in ledger.get("codex", {}).values():
        if counts.get("day"):
            days.append(counts["day"])
        if seed and (counts.get("day") or "") <= through:
            continue
        sources["codex"]["all"] += counts["all"]
        sources["codex"]["fresh"] += counts["fresh"]
    for name in ("cursor", "antigravity", "grok"):
        for counts in ledger.get(name, {}).values():
            if counts.get("day"):
                days.append(counts["day"])
            if seed and (counts.get("day") or "") <= through:
                continue
            sources[name]["all"] += counts["all"]
            sources[name]["fresh"] += counts["fresh"]
    totals = {
        "all": sum(s["all"] for s in sources.values()),
        "fresh": sum(s["fresh"] for s in sources.values()),
    }
    codex_breakdown = {field: 0 for field in CODEX_FIELDS}
    for counts in ledger.get("codex", {}).values():
        for field in CODEX_FIELDS:
            codex_breakdown[field] += int(counts.get(field, 0) or 0)
    totals["breakdown"] = {"codex": codex_breakdown}
    return sources, totals, min(days) if days else None


def compute(home, ledger_path, published=None):
    ledger = load_ledger(ledger_path)
    update_ledger(
        ledger,
        scan_claude(home),
        scan_codex(home),
        scan_stats_cache(home),
        scan_cursor(home),
        scan_antigravity(home),
        scan_grok(home),
    )
    result = summarize(ledger)
    # Counting less than what is published means the ledger was lost and rebuilt from
    # fewer logs. Start from the published total so uploads resume with the next day's usage.
    seed = seed_from(published) if published and not ledger.get("published") else None
    if seed and seed["all"] > result[1]["all"]:
        ledger["published"] = seed
        result = summarize(ledger)
    save_ledger(ledger, ledger_path)
    return result


def build_output(totals, since, now=None):
    now = now or datetime.now(timezone.utc)
    output = {
        "total": int(totals["all"]),
        "fresh": int(totals["fresh"]),
        "since": since,
        "updated": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if totals.get("breakdown"):
        output["breakdown"] = totals["breakdown"]
    return output


def render(output):
    return json.dumps(output, indent=2) + "\n"


def write_output(output, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(render(output))


def summary_line(sources, totals, since):
    parts = [f"{name} {c['all']}/{c['fresh']}" for name, c in sources.items()]
    parts.append(f"total {totals['all']}/{totals['fresh']} since {since}")
    return "  ".join(parts)


def find_gh():
    gh = shutil.which("gh")
    if gh:
        return gh
    for candidate in GH_FALLBACKS:
        if os.path.exists(candidate):
            return candidate
    raise SystemExit("gh CLI not found")


def gh_api(gh, args, body=None):
    cmd = [gh, "api"] + args
    if body is not None:
        cmd += ["--input", "-"]
    return subprocess.run(cmd, input=body, capture_output=True, text=True)


def fetch_published(gh):
    """(blob sha, parsed JSON) of the published file, or None if it is not on the branch yet."""
    got = gh_api(gh, [f"{ENDPOINT}?ref={BRANCH}"])
    if got.returncode != 0:
        if "404" in got.stderr:
            return None
        raise SystemExit(f"gh api GET failed: {got.stderr.strip()}")
    remote = json.loads(got.stdout)
    try:
        current = json.loads(base64.b64decode(remote.get("content") or "").decode())
    except ValueError:
        current = {}
    return remote["sha"], current


def upload(gh, published, output):
    if published is None:
        print(f"{REMOTE_PATH} is not on {BRANCH} yet; skipping upload")
        return
    sha, current = published
    remote_updated = current.get("updated")
    if remote_updated:
        try:
            age_hours = (datetime.now(timezone.utc) - datetime.strptime(remote_updated, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)).total_seconds() / 3600
            if age_hours > 30:
                print(f"warning: remote token data is {age_hours:.1f}h old; attempting refresh")
        except ValueError:
            print("warning: remote token data has an invalid updated timestamp")
    # Never make the card go down
    if output["total"] <= current.get("total", 0):
        print(f"remote total {current.get('total')} is not below {output['total']}; skipping upload")
        return
    body = json.dumps({
        "message": "Update token spend",
        "content": base64.b64encode(render(output).encode()).decode(),
        "sha": sha,
        "branch": BRANCH,
    })
    put = gh_api(gh, ["-X", "PUT", ENDPOINT], body=body)
    if put.returncode != 0:
        raise SystemExit(f"gh api PUT failed: {put.stderr.strip()}")
    print(f"uploaded {REMOTE_PATH} to {BRANCH}")


def plist_path(home):
    return os.path.join(home, "Library", "LaunchAgents", f"{LABEL}.plist")


def install(home):
    import plistlib  # only needed here; the homebrew python3 on this Mac fails to import it

    dest_dir = support_dir(home)
    os.makedirs(dest_dir, exist_ok=True)
    script = os.path.join(dest_dir, "token_spend.py")
    if os.path.abspath(__file__) != os.path.abspath(script):
        shutil.copyfile(os.path.abspath(__file__), script)
    log = os.path.join(home, "Library", "Logs", "token-spend.log")
    plist = plist_path(home)
    os.makedirs(os.path.dirname(plist), exist_ok=True)
    with open(plist, "wb") as fh:
        plistlib.dump({
            "Label": LABEL,
            # /usr/bin/python3 survives Homebrew and Xcode upgrades
            "ProgramArguments": [SYSTEM_PYTHON if os.path.exists(SYSTEM_PYTHON) else os.path.abspath(sys.executable), script, "--upload"],
            "StartInterval": 21600,
            "RunAtLoad": True,
            "StandardOutPath": log,
            "StandardErrorPath": log,
            "EnvironmentVariables": {"PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"},
        }, fh)
    uid = os.getuid()
    subprocess.run(["launchctl", "bootout", f"gui/{uid}/{LABEL}"], capture_output=True)
    subprocess.run(["launchctl", "bootstrap", f"gui/{uid}", plist], check=True)
    print(f"installed {plist}")


def uninstall(home):
    plist = plist_path(home)
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"], capture_output=True)
    if os.path.exists(plist):
        os.remove(plist)
    print(f"removed {plist}")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--write", metavar="PATH", help="write tokens.json to PATH")
    parser.add_argument("--upload", action="store_true", help="publish tokens.json to GitHub via gh")
    parser.add_argument("--install", action="store_true", help="install the 6-hourly launchd job")
    parser.add_argument("--uninstall", action="store_true", help="remove the launchd job")
    parser.add_argument("--ledger", metavar="PATH", help="ledger file (default: Application Support)")
    parser.add_argument("--home", metavar="PATH", help="home directory to scan (default: ~)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    home = os.path.abspath(os.path.expanduser(args.home)) if args.home else os.path.expanduser("~")
    if args.install:
        return install(home)
    if args.uninstall:
        return uninstall(home)
    if args.write and os.environ.get("GITHUB_ACTIONS") and os.path.isfile(args.write):
        token = _cursor_env_token()
        if not token:
            print("CURSOR_TOKEN unset; leaving %s unchanged" % args.write)
            return
        output, changed = bump_tokens_from_dashboard(args.write, token)
        print("tokens file %s -> %s" % (changed, output.get("total")))
        if changed:
            write_output(output, args.write)
        return
    ledger_path = args.ledger or os.path.join(support_dir(home), "ledger.json")
    gh = published = None
    if args.upload:
        gh = find_gh()
        published = fetch_published(gh)
    sources, totals, since = compute(home, ledger_path, published and published[1])
    print(summary_line(sources, totals, since))
    output = build_output(totals, since)
    if args.write:
        write_output(output, args.write)
    if args.upload:
        upload(gh, published, output)


if __name__ == "__main__":
    main()
