"""Workspace plugins: a place a run's tools act on, with files to read and write and a shell.

``base`` holds what every workspace fills in; ``local`` is a folder on this machine.
"""

from ostro.plugins.workspaces.base import BaseWorkspace, Execution
from ostro.plugins.workspaces.local import LocalWorkspace, LocalWorkspaceConfig

__all__ = ["BaseWorkspace", "Execution", "LocalWorkspace", "LocalWorkspaceConfig"]
