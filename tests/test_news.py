from datetime import UTC, datetime

import pandas as pd

from fplagent.availability import ClaimType
from fplagent.news.claims import Context, LLMExtractor, RuleExtractor
from fplagent.news.fetch import extract
from fplagent.news.players import PlayerLinker, norm

PLAYERS = pd.DataFrame({
    "name": ["Gabriel dos Santos Magalhães", "Gabriel Martinelli Silva", "Ezri Konsa Ngoyo",
             "Nicolas Jackson", "Raúl Jiménez", "Pascal Groß", "Martin Ødegaard", "Sam Jackson"],
    "web_name": ["Gabriel", "Martinelli", "Konsa", "N.Jackson", "Raúl", "Groß", "Ødegaard",
                 "S.Jackson"],
    "selected_by_percent": [30.0, 2.0, 8.0, 15.0, 3.0, 10.0, 6.0, 0.1],
}, index=[1, 2, 3, 4, 5, 6, 7, 8])
CTX = Context("test", "https://example.com", datetime(2026, 12, 11, tzinfo=UTC))


def test_names_normalise():
    assert norm("Groß") == "gross"
    assert norm("Ødegaard") == "odegaard"
    assert norm("N.Jackson") == "n jackson"


def test_linker_prefers_longest_and_handles_ambiguity():
    link = PlayerLinker(PLAYERS)
    assert link.players_in("Gabriel Martinelli came off the bench") == {2}
    assert link.players_in("Gabriel kept another clean sheet") == {1}
    assert link.players_in("Odegaard and Gross both started") == {6, 7}
    # Nicolas Jackson is 150x more owned than Sam Jackson, so plain "Jackson" means him
    assert link.players_in("Jackson has gone four without a goal") == {4}


def test_rules_find_rotation_and_injury():
    text = ("Konsa's starts look uncertain after he was benched on Wednesday. "
            "Nicolas Jackson has been ruled out for three weeks with a hamstring problem. "
            "Gabriel, Martinelli, Konsa and Groß all feature in the best XI.")
    claims = RuleExtractor().extract(text, CTX, PlayerLinker(PLAYERS))
    kinds = {(c.player_id, c.claim) for c in claims}
    assert (3, ClaimType.ROTATION_RISK) in kinds
    assert (4, ClaimType.OUT) in kinds
    assert all(c.player_id not in (1, 2, 6) for c in claims)  # a list of names isn't news


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def complete_json(self, system, user):
        self.calls += 1
        return self.reply


def test_llm_extractor_parses_and_drops_junk():
    reply = ('{"claims": [[1, "Konsa (AVL)", "rotation_risk", 0.6], '
             '[1, "Nobody", "out", 0.9], [1, "Konsa (AVL)", "on_holiday", 0.9], '
             '[7, "Konsa (AVL)", "out", 0.9], [1, "Gabriel (ARS)", "out", 0.9]]}')
    llm = FakeLLM(reply)
    text = ("Konsa may only start if Saliba plays against Real Madrid on Wednesday. "
            "Gabriel, Martinelli and Gross all look like great picks this week.")
    claims = LLMExtractor(llm).extract(text, CTX, PlayerLinker(PLAYERS),
                                       names={3: "Konsa (AVL)", 1: "Gabriel (ARS)"})
    assert llm.calls == 1
    # unknown player, unknown claim type, bad sentence number, and a player who isn't
    # in that sentence are all dropped
    assert [(c.player_id, c.claim) for c in claims] == [(3, ClaimType.ROTATION_RISK)]
    assert claims[0].evidence.startswith("Konsa may only start")


def test_llm_not_called_without_candidate_sentences():
    llm = FakeLLM('{"claims": []}')
    text = "Gabriel, Martinelli and Gross all look like great picks this week."
    assert LLMExtractor(llm).extract(text, CTX, PlayerLinker(PLAYERS)) == []
    assert llm.calls == 0


def test_extract_article_text_and_date():
    html = """<html><head><meta property="og:title" content="GW15 team news">
    <meta property="article:published_time" content="2026-12-10T09:00:00Z"></head>
    <body><nav>Home | Fixtures | Subscribe now</nav><article>
    <p>Konsa was benched in midweek and his starts now look uncertain.</p>
    <p>Subscribe to our newsletter</p></article></body></html>"""
    a = extract(html, "https://example.com/a", "test")
    assert a.title == "GW15 team news"
    assert a.published_at.startswith("2026-12-10T09:00")
    assert "Konsa was benched" in a.text and "newsletter" not in a.text
