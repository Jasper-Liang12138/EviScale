import re
from types import SimpleNamespace

from eviscale.adapters.task2.semantics import StanzaSemanticParser, Task2SemanticsPolicy
from eviscale.contracts import ClauseLogic, QueryPolarity


class Node:
    def __init__(self, label, *children):
        self.label = label
        self.children = list(children)


def leaf(text):
    return Node(text)


def document(text, tree):
    tokens = []
    words = []
    for match in re.finditer(r"[A-Za-z0-9-]+|[^\w\s]", text):
        word = SimpleNamespace(
            text=match.group(),
            lemma=match.group().lower(),
            start_char=match.start(),
            end_char=match.end(),
            xpos=(
                "CD"
                if match.group().lower() in {"one", "two", "three", "four"}
                or match.group().isdigit()
                else "NN"
            ),
        )
        words.append(word)
        tokens.append(SimpleNamespace(
            text=match.group(),
            start_char=match.start(),
            end_char=match.end(),
            words=[word],
        ))
    return SimpleNamespace(
        sentences=[SimpleNamespace(tokens=tokens, words=words, constituency=tree)]
    )


class FakePipeline:
    def __init__(self, documents):
        self.documents = documents

    def __call__(self, text):
        if text in self.documents:
            return self.documents[text]
        tree = Node("ROOT", Node("S", *(leaf(token) for token in re.findall(r"[A-Za-z0-9-]+|[^\w\s]", text))))
        return document(text, tree)


def test_np_internal_coordination_stays_atomic():
    text = "Left and right each one pair of pins"
    tree = Node(
        "ROOT",
        Node(
            "NP",
            leaf("Left"),
            Node("CC", leaf("and")),
            leaf("right"),
            leaf("each"),
            leaf("one"),
            leaf("pair"),
            leaf("of"),
            leaf("pins"),
        ),
    )
    parser = StanzaSemanticParser(pipeline=FakePipeline({text: document(text, tree)}))

    clauses, diagnostic = parser.parse_option("D", text)

    assert [row.text for row in clauses] == [text]
    assert clauses[0].logic is ClauseLogic.ATOMIC
    assert diagnostic.fallback_used


def test_top_level_attributes_split_with_exact_offsets():
    text = "Three pins, D-shaped package"
    tree = Node(
        "ROOT",
        Node(
            "FRAG",
            Node("NP", leaf("Three"), leaf("pins")),
            leaf(","),
            Node("NP", leaf("D-shaped"), leaf("package")),
        ),
    )
    parser = StanzaSemanticParser(pipeline=FakePipeline({text: document(text, tree)}))

    clauses, diagnostic = parser.parse_option("B", text)

    assert not diagnostic.fallback_used
    assert [row.text for row in clauses] == ["Three pins", "D-shaped package"]
    assert all(row.logic is ClauseLogic.AND_REQUIRED for row in clauses)
    assert all(row.text == text[row.source_start:row.source_end] for row in clauses)


def test_top_level_or_compiles_or_expression():
    text = "Circular package or D-shaped package"
    tree = Node(
        "ROOT",
        Node(
            "FRAG",
            Node("NP", leaf("Circular"), leaf("package")),
            Node("CC", leaf("or")),
            Node("NP", leaf("D-shaped"), leaf("package")),
        ),
    )
    parser = StanzaSemanticParser(pipeline=FakePipeline({text: document(text, tree)}))

    clauses, _ = parser.parse_option("B", text)

    assert len(clauses) == 2
    assert all(row.logic is ClauseLogic.OR_ALTERNATIVE for row in clauses)


def test_bare_numeric_comma_sequence_stays_atomic():
    text = "Numbering order is ELINE-100, 80, 75, 50"
    tree = Node(
        "ROOT",
        Node(
            "NP",
            Node("NP", leaf("Numbering"), leaf("order")),
            leaf("is"),
            leaf("ELINE-100"),
            leaf(","),
            leaf("80"),
            leaf(","),
            leaf("75"),
            leaf(","),
            leaf("50"),
        ),
    )
    parser = StanzaSemanticParser(pipeline=FakePipeline({text: document(text, tree)}))

    clauses, diagnostic = parser.parse_option("D", text)

    assert [row.text for row in clauses] == [text]
    assert clauses[0].logic is ClauseLogic.ATOMIC
    assert diagnostic.fallback_used


def test_question_polarity_is_python_owned():
    parser = StanzaSemanticParser(pipeline=FakePipeline({}))
    policy = Task2SemanticsPolicy(parser)
    false_question = SimpleNamespace(
        question="Which description is incorrect?",
        options=(
            SimpleNamespace(option_id="A", content="Three pins"),
            SimpleNamespace(option_id="B", content="Four pins"),
        ),
    )
    encoded_question = SimpleNamespace(
        question="Which wiring is incorrect?",
        options=(
            SimpleNamespace(option_id="A", content="Left wiring is correct"),
            SimpleNamespace(option_id="B", content="Right wiring is incorrect"),
            SimpleNamespace(option_id="C", content="Both are correct"),
        ),
    )

    false_spec = policy.compile_semantics(false_question, {"A", "B"})
    encoded_spec = policy.compile_semantics(encoded_question, {"A", "B"})

    assert false_spec.question.polarity is QueryPolarity.SELECT_FALSE
    assert encoded_spec.question.polarity is QueryPolarity.SELECT_TRUE


def test_answer_validation_is_owned_by_task2():
    policy = Task2SemanticsPolicy(StanzaSemanticParser(pipeline=FakePipeline({})))
    assert policy.normalize_answer(" c ") == "C"
    assert policy.normalize_answer("Z") is None
    assert policy.legal_answer_ids == frozenset("ABCDE")
