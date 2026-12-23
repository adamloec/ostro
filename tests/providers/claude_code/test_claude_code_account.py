"""Claude Code's account: a stand-in for ``claude`` picks a credential in the order it documents."""

import asyncio
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ostro.lib.exceptions import SignInError
from ostro.providers import ClaudeCodeAccount

STAND_IN = f"""#!{sys.executable}
import json, os, sys, time
from pathlib import Path

here = Path(__file__).parent
kept = here / "signed-in"
given = os.environ.get
if sys.argv[1:] == ["auth", "login"]:
    (here / "login").write_text(str(os.getpid()))
    if (here / "hangs").exists():
        time.sleep(60)
    if (here / "gives-up").exists():
        sys.exit(1)
    kept.write_text("")
    sys.exit(0)
assert sys.argv[1:] == ["auth", "status"]
if (here / "says").exists():
    print((here / "says").read_text())
    sys.exit("error: unknown command 'auth'")
if (here / "hangs").exists():
    time.sleep(60)
clouds = "ANTHROPIC_AWS", "ANTHROPIC_GOOGLE_CLOUD", "BEDROCK", "FOUNDRY", "MANTLE", "VERTEX"
if any(given(f"CLAUDE_CODE_USE_{{cloud}}") for cloud in clouds):
    method = "third_party"
elif given("ANTHROPIC_AUTH_TOKEN"):
    method = "a stray token"
elif given("ANTHROPIC_API_KEY"):
    method = "api_key"
elif (here / "helper").exists():
    method = "api_key_helper"
elif given("CLAUDE_CODE_OAUTH_TOKEN"):
    method = "oauth_token"
elif given("ANTHROPIC_PROFILE") or given("ANTHROPIC_FEDERATION_RULE_ID"):
    method = "a stray profile"
else:
    method = "claude.ai" if kept.exists() else "none"
expires = kept.read_text() if method == "claude.ai" else ""
print(json.dumps({{
    "loggedIn": method != "none", "authMethod": method, "loginExpiresAt": expires or None,
}}))
sys.exit(method == "none")
"""


@pytest.fixture
def machine(tmp_path, monkeypatch) -> Path:
    """The folder a stand-in ``claude`` lives in, with no credential in the environment."""
    for name in (*ClaudeCodeAccount.outranking, "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    program = tmp_path / "claude"
    program.write_text(STAND_IN)
    program.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    return tmp_path


async def test_a_machine_nobody_signed_in_on_is_not_signed_in(machine):
    found = await ClaudeCodeAccount().status()

    assert (found.signed_in, found.method, found.expires_at) == (False, "none", None)


async def test_a_plan_is_signed_in_to_until_its_sign_in_ends(machine):
    ends = datetime.now(UTC) + timedelta(days=3)
    (machine / "signed-in").write_text(ends.isoformat())
    before = await ClaudeCodeAccount().status()
    (machine / "signed-in").write_text("2026-01-02T03:04:05.000Z")
    after = await ClaudeCodeAccount().status()

    assert (before.signed_in, before.method, before.expires_at) == (True, "claude.ai", ends)
    assert (after.signed_in, after.expired) == (False, True)


async def test_a_year_long_token_in_the_environment_is_a_plan(machine, monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "made with claude setup-token")

    found = await ClaudeCodeAccount().status()

    assert (found.signed_in, found.method) == (True, "oauth_token")


@pytest.mark.parametrize("name", ClaudeCodeAccount.outranking)
async def test_a_stray_credential_is_never_used_in_place_of_the_account(
    machine, monkeypatch, name,
):
    (machine / "signed-in").touch()
    monkeypatch.setenv(name, "meant for something else")

    plan = await ClaudeCodeAccount().status()
    key = await ClaudeCodeAccount(api_key="sk-mine").status()

    assert (plan.signed_in, plan.method) == (True, "claude.ai")
    assert (key.signed_in, key.method) == (True, "api_key")


async def test_a_key_is_used_as_given_and_never_shown(machine):
    account = ClaudeCodeAccount(api_key="sk-mine")

    assert account.env["ANTHROPIC_API_KEY"] == "sk-mine"
    assert "sk-mine" not in repr(account) + account.model_dump_json()
    with pytest.raises(ValueError, match="at least 1 character"):
        ClaudeCodeAccount(api_key="")


async def test_signing_in_goes_through_claude_code_and_leaves_the_account_signed_in(machine):
    found = await ClaudeCodeAccount().sign_in()

    assert (found.signed_in, found.method) == (True, "claude.ai")


async def test_a_key_has_nothing_to_sign_in_to(machine):
    found = await ClaudeCodeAccount(api_key="sk-mine").sign_in()

    assert found.signed_in
    assert not (machine / "login").exists()


async def test_a_sign_in_the_person_gives_up_on_fails(machine):
    (machine / "gives-up").touch()

    with pytest.raises(SignInError, match="did not finish"):
        await ClaudeCodeAccount().sign_in()


async def test_a_key_helper_in_claude_codes_settings_shows_as_not_signed_in(machine):
    (machine / "helper").touch()

    found = await ClaudeCodeAccount().status()

    assert (found.signed_in, found.method) == (False, "api_key_helper")
    with pytest.raises(SignInError, match="another credential") as failure:
        await ClaudeCodeAccount().sign_in()
    assert failure.value.context == {"command": "claude", "method": "api_key_helper"}


async def test_a_sign_in_that_is_cancelled_stops_claude_code(machine):
    (machine / "hangs").touch()
    signing_in = asyncio.create_task(ClaudeCodeAccount().sign_in())
    while not (machine / "login").exists() or not (machine / "login").read_text():
        await asyncio.sleep(0.01)
    signing_in.cancel()

    with pytest.raises(asyncio.CancelledError):
        await signing_in
    with pytest.raises(ProcessLookupError):
        os.kill(int((machine / "login").read_text()), 0)


async def test_no_answer_is_an_error_that_says_what_to_do(machine):
    with pytest.raises(SignInError, match="Install it from"):
        await ClaudeCodeAccount(command="claude-is-not-here").status()

    (machine / "says").write_text("not JSON")
    with pytest.raises(SignInError, match="unknown command 'auth'.*claude update"):
        await ClaudeCodeAccount().status()

    (machine / "says").unlink()
    (machine / "hangs").touch()
    with pytest.raises(SignInError, match="within 0.2 seconds"):
        await ClaudeCodeAccount(timeout_seconds=0.2).status()
