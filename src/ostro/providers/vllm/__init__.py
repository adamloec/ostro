"""Open models on this machine, run by vLLM: ``VLLM``, and what it knows of a model.

It needs the ``ostro[vllm]`` extra, and macOS on Apple silicon or Linux with an NVIDIA GPU.
"""

from ostro.providers.vllm.models import OpenModel, Progress
from ostro.providers.vllm.provider import VLLM

__all__ = ["VLLM", "OpenModel", "Progress"]
