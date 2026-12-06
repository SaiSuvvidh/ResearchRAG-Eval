"""Citation parsing is used to report citation coverage and invalid source references."""

from rag.generation.answer import Conversation, parse_citations


def test_parse_citations():
    used, invalid = parse_citations("A [1]. B [2, 3][7]. C has none.", 5)

    assert used == {1, 2, 3}
    assert invalid == [7]


def test_conversation_keeps_only_recent_turns():
    conversation = Conversation(max_turns=2)
    conversation.add("first", "answer one")
    conversation.add("second", "answer two")
    conversation.add("third", "answer three")

    assert conversation.history() == (
        "User: second\nAssistant: answer two\n"
        "User: third\nAssistant: answer three"
    )
