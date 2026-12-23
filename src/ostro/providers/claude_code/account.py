"""Claude Code — the account it runs on: a person's own Claude plan, or an API key.

    account = ClaudeCodeAccount()
    if not (await account.status()).signed_in:
        await account.sign_in()

Ostro runs the ``claude`` program for both, and Claude Code keeps the sign-in.
"""

import asyncio
import json
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, ClassVar

from pydantic import Field

from ostro.lib.exceptions import SignInError
from ostro.providers.account import BaseAccount, SignIn


class ClaudeCodeAccount(BaseAccount):
    """The account Claude Code runs on: the plan it is signed in to, or an API key given here.

    Without an ``api_key``, it runs on the Claude plan of whoever signed in to Claude Code on this
    machine, or whose year-long token, made with ``claude setup-token``, is in
    ``CLAUDE_CODE_OAUTH_TOKEN``. Claude Code reads both itself. With one, each request is billed
    to the key.

    Claude Code prefers most other credentials to a plan, so an ``ANTHROPIC_API_KEY`` meant for
    something else would be billed without a word. ``env`` therefore blanks each one, and
    ``status`` says what Claude Code would use, so one set where ``env`` cannot reach, such as an
    ``apiKeyHelper`` in its settings, shows as not signed in.

    Anthropic allows a plan for a person's own use. A product for others needs an API key:
    https://code.claude.com/docs/en/legal-and-compliance

    Attributes:
        outranking: The variables that would have Claude Code use another account. It takes a
            blank one as unset.
        plan: The methods of signing in that use a Claude plan, by Claude Code's names.
        installing: How to get Claude Code, for the error when it is missing.
    """

    outranking: ClassVar[tuple[str, ...]] = (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_FEDERATION_RULE_ID",
        "ANTHROPIC_PROFILE",
        "CLAUDE_CODE_USE_ANTHROPIC_AWS",
        "CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_FOUNDRY",
        "CLAUDE_CODE_USE_MANTLE",
        "CLAUDE_CODE_USE_VERTEX",
    )
    plan: ClassVar[frozenset[str]] = frozenset({"claude.ai", "oauth_token"})
    installing: ClassVar[str] = "Install it from https://code.claude.com/docs/en/setup"

    api_key: str | None = Field(
        default=None,
        min_length=1,
        repr=False,
        exclude=True,
        description="An Anthropic API key to bill each request to. None uses the Claude plan "
        "Claude Code is signed in to. It never shows in repr or a dump, but a shell command "
        "Claude Code runs can read it.",
    )
    command: str = Field(default="claude", description="The Claude Code program.")
    timeout_seconds: float = Field(
        default=30, description="How long Claude Code may take to say whether it is signed in.",
    )

    @property
    def env(self) -> dict[str, str]:
        """The variables Claude Code is run with: every other credential blank, and the key."""
        blank = dict.fromkeys(self.outranking, "")
        return blank if self.api_key is None else {**blank, "ANTHROPIC_API_KEY": self.api_key}

    async def status(self) -> SignIn:
        """Return what Claude Code would run on, as ``claude auth status`` says.

        It does not try the credential: a key or token that was revoked shows as signed in, and
        fails the first run.

        Raises:
            SignInError: Claude Code is missing, or gave no answer within ``timeout_seconds``.
        """
        pipe = asyncio.subprocess.PIPE
        async with self.running("auth", "status", stdout=pipe, stderr=pipe) as process:
            try:
                async with asyncio.timeout(self.timeout_seconds):
                    output, errors = await process.communicate()
            except TimeoutError as error:
                raise self.failure(
                    f"Claude Code did not say whether it is signed in within "
                    f"{self.timeout_seconds:g} seconds",
                ) from error
        try:
            said = json.loads(output)
            method = said["authMethod"]
            found = SignIn(
                signed_in=said["loggedIn"], method=method, expires_at=said.get("loginExpiresAt"),
            )
        except (ValueError, KeyError, TypeError) as error:
            told = errors.decode(errors="replace").strip() or "no reason given"
            raise self.failure(
                f"Claude Code did not say whether it is signed in: {told}. "
                "An old version cannot: update it with claude update",
            ) from error
        wanted = self.plan if self.api_key is None else {"api_key"}
        found.signed_in = found.signed_in and method in wanted and not found.expired
        return found

    async def sign_in(self) -> SignIn:
        """Sign a person in to their Claude plan with ``claude auth login``.

        It opens Anthropic's page in the browser. When none opens, it prints the page's address
        to this process's output, and reads the code the page gives from its input. Signing in
        again renews a sign-in that is about to end. With an ``api_key`` there is nothing to sign
        in to, and it only returns ``status``.

        Raises:
            SignInError: Claude Code is missing, the sign-in did not finish, or Claude Code would
                still use another credential.
        """
        if self.api_key is None:
            async with self.running("auth", "login") as process:
                if await process.wait() != 0:
                    raise self.failure("The sign-in to Claude did not finish")
        found = await self.status()
        if not found.signed_in:
            raise self.failure(
                f"Claude Code is set to use another credential ({found.method}), not this "
                "account. Look in its settings",
                method=found.method,
            )
        return found

    @asynccontextmanager
    async def running(
        self, *arguments: str, **streams: int,
    ) -> AsyncGenerator[asyncio.subprocess.Process]:
        """Run Claude Code with ``arguments`` on this account, and stop it if it is still going.

        Raises:
            SignInError: Claude Code is missing.
        """
        try:
            process = await asyncio.create_subprocess_exec(
                self.command, *arguments, env={**os.environ, **self.env}, **streams,
            )
        except FileNotFoundError as error:
            raise self.failure(f"Claude Code was not found. {self.installing}") from error
        try:
            yield process
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()

    def failure(self, message: str, **context: Any) -> SignInError:
        """Return the error that says ``message``, with the program it is about."""
        return SignInError(message, context={"command": self.command, **context})
