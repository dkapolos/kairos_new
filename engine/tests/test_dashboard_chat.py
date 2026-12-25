"""The Streamlit chat runs on the same router: it must survive plans, custom games and clarifications."""
import pathlib

import pytest

from live_questions import Q3, Q4
from test_live_question_regressions import world  # noqa: F401  (fixture)

testing = pytest.importorskip("streamlit.testing.v1")
CHAT = pathlib.Path(__file__).resolve().parents[1] / "kairos" / "dashboard" / "chat.py"


@pytest.mark.parametrize("q,expected", [
    (Q4, ["Διακλαδική θεσμική ανθεκτικότητα", "Κοινές κινήσεις κεφαλαίου και εργασίας", "HC3"]),
    (Q3, ["3/8"]),
    ("Ποια είναι η πρόβλεψη ανάπτυξης στον κλάδο Z;", ["Z"]),
])
def test_the_dashboard_shows_the_same_answer_and_coverage(world, q, expected):  # noqa: F811
    at = testing.AppTest.from_file(str(CHAT), default_timeout=120).run()
    assert not at.exception, at.exception
    at.chat_input[0].set_value(q).run()
    assert not at.exception, at.exception
    shown = "\n".join(m.value for m in at.markdown)
    for x in expected:
        assert x in shown, shown[-1500:]
