"""Unit tests verifying Samarth's AI identity, creator credits, and persona honorifics.

Validates:
1. Identity inquiries strictly name "Samarth's AI".
2. Creator credits strictly name "Devill KK assisted by Shashank Dev, and co-assisted by team Code Samarth."
3. Zero mention of base model names (Llama, Qwen, Gemma, Meta, OpenAI, Alibaba).
4. Respectful address ("Sir" by default, "Ma'am" when female indicated).
5. Spoken response formatting incorporates respectful honorifics.
"""

import pytest

from backend.orchestrator.agent import MasterOrchestrator, SAMARTH_CREATORS, SAMARTH_NAME
from backend.tools.voice_interface import VoiceInterface


@pytest.fixture
def orchestrator():
    return MasterOrchestrator()


@pytest.fixture
def voice():
    return VoiceInterface(model_size="tiny")


def test_1_identity_and_creator_inquiry(orchestrator):
    """Test 1: Asking who made the AI returns the exact required creators and name."""
    queries = [
        "Who made you?",
        "Who created you?",
        "Who developed you?",
        "What is your name?",
        "Who are you?",
    ]

    for q in queries:
        resp = orchestrator.process(q)
        assert resp.model_used == SAMARTH_NAME
        assert SAMARTH_NAME in resp.response_text
        assert "Devill KK" in resp.response_text
        assert "Shashank Dev" in resp.response_text
        assert "Code Samarth" in resp.response_text
        assert resp.response_text.startswith("Sir")

        # Zero mention of underlying model brands
        text_lower = resp.response_text.lower()
        for forbidden in ["llama", "qwen", "gemma", "meta", "openai", "alibaba"]:
            assert forbidden not in text_lower, f"Found forbidden model brand '{forbidden}' in response!"


def test_2_female_honorific_support(orchestrator):
    """Test 2: When female context is indicated, AI addresses user as Ma'am."""
    query = "I am a girl, who developed you?"
    resp = orchestrator.process(query)
    assert resp.response_text.startswith("Ma'am")
    assert SAMARTH_NAME in resp.response_text
    assert "Devill KK" in resp.response_text


def test_3_voice_spoken_response_honorific(voice):
    """Test 3: Voice response filter prefixes honorifics appropriately."""
    spoken_sir = voice.format_spoken_response("CODING", "code here", honorific="Sir")
    assert spoken_sir.startswith("Sir,")

    spoken_maam = voice.format_spoken_response("CODING", "code here", honorific="Ma'am")
    assert spoken_maam.startswith("Ma'am,")

    spoken_tree = voice.format_spoken_response("FILE_SEARCH", "tree text", honorific="Sir")
    assert spoken_tree.startswith("Sir,")


def test_4_identity_colloquial_shorthand(orchestrator):
    """Test 4: Shorthand / colloquial identity queries strictly return Samarth's AI identity."""
    colloquial_queries = [
        "tell me abt u",
        "about you",
        "who made u",
        "who r u",
        "what's ur name",
    ]
    for q in colloquial_queries:
        resp = orchestrator.process(q)
        assert resp.model_used == SAMARTH_NAME
        assert SAMARTH_NAME in resp.response_text
        assert "Devill KK" in resp.response_text
        assert "Shashank Dev" in resp.response_text
        assert "Code Samarth" in resp.response_text
        assert resp.response_text.startswith("Sir")


def test_5_never_self_identifies_as_sovereign_ai(orchestrator):
    """Test 5: The AI strictly never self-identifies as 'sovereign, air-gapped AI assistant' or 'sovereign AI'."""
    queries = [
        "What are you?",
        "Introduce yourself",
        "Who are you?",
    ]
    for q in queries:
        resp = orchestrator.process(q)
        text_lower = resp.response_text.lower()
        assert "sovereign, air-gapped" not in text_lower, f"Forbidden phrase in response for '{q}': {resp.response_text}"
        assert "sovereign ai" not in text_lower, f"Forbidden phrase in response for '{q}': {resp.response_text}"
        assert SAMARTH_NAME in resp.response_text


def test_6_mic_command_interception(orchestrator):
    """Test 6: Voice control queries (mic on, mic off, etc.) return instant confirmations."""
    off_queries = ["/mic off", "mic off", "turn off mic", "mic band karo"]
    for q in off_queries:
        resp = orchestrator.process(q)
        assert "deactivated" in resp.response_text.lower() or "closed" in resp.response_text.lower()
        assert resp.response_text.startswith("Sir")
        assert "VoiceControl" in resp.tools_invoked

    on_queries = ["/mic on", "mic on", "turn on mic", "mic chalu karo"]
    for q in on_queries:
        resp = orchestrator.process(q)
        assert "active" in resp.response_text.lower()
        assert resp.response_text.startswith("Sir")
        assert "VoiceControl" in resp.tools_invoked


def test_7_multi_turn_history_does_not_decay_to_sir(orchestrator):
    """Test 7: After more than 6 messages in a session, responses do not revert to just 'Sir,'."""
    sid = orchestrator.chat_history.create_session("Multi-turn Decay Regression Test")
    for i in range(1, 9):
        role = "user" if i % 2 == 1 else "assistant"
        orchestrator.chat_history.save_message(sid, role, f"Turn {i} message")

    resp = orchestrator.process("What are 3 practical tips for staying focused while studying?", session_id=sid)
    ans = resp.response_text.strip()
    assert ans not in ("Sir", "Sir,", "Sir.", "Ma'am", "Ma'am,", "Ma'am.")
    assert len(ans.split()) > 10, f"Expected detailed answer, got: '{ans}'"
    assert ans.startswith("Sir")




