"""The base of every outside agent's account: how it is signed in, and what it is billed to."""

from abc import ABC, abstractmethod
from datetime import UTC, datetime

from pydantic import AwareDatetime, BaseModel, Field


class SignIn(BaseModel):
    """Whether an outside agent is signed in to the account it was given, and how."""

    signed_in: bool = Field(
        description="Whether a run would use the account: its plan, or its API key.",
    )
    method: str = Field(
        description="How the agent would sign in now, by its own name for it, such as claude.ai. "
        "When it is not signed in, this can say what stands in the way.",
    )
    expires_at: AwareDatetime | None = Field(
        default=None, description="When the sign-in ends, or None when that is not known.",
    )

    @property
    def expired(self) -> bool:
        """Whether the sign-in has ended."""
        return self.expires_at is not None and self.expires_at <= datetime.now(UTC)


class BaseAccount(BaseModel, ABC):
    """Base for the account an outside agent runs on.

    The agent's own program signs a person in and keeps what proves it. Ostro asks whether it is
    signed in and starts its sign-in, and never sees, takes or keeps a token.
    """

    @property
    @abstractmethod
    def env(self) -> dict[str, str]:
        """The variables the agent's program is run with, over this process's own.

        They make it use this account, whatever other credentials the environment holds.
        """

    @abstractmethod
    async def status(self) -> SignIn:
        """Return whether the agent is signed in, without changing anything.

        Raises:
            SignInError: The agent's program is missing, or gave no answer.
        """

    @abstractmethod
    async def sign_in(self) -> SignIn:
        """Sign a person in through the agent's own sign-in, and return how it stands after.

        It waits for as long as the person takes. Cancel it to give up.

        Raises:
            SignInError: The agent's program is missing, the sign-in did not finish, or the agent
                would still not use this account after it.
        """
