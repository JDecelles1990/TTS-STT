"""Speech-to-Text provider interfaces and implementations."""

from services.stt.base import STTCallbacks, STTProvider
from services.stt.mock_provider import MockSTTProvider

__all__ = ["MockSTTProvider", "STTCallbacks", "STTProvider"]
