from collections import Counter

from banshock.lexicon import Lexicon, derive_lexicon, log_odds_dirichlet
from banshock.text import tokenize


def test_tokenize_strips_quotes_and_urls():
    body = "> quoted slurword here\nmy reply https://example.com/x isn't long"
    assert tokenize(body) == ["my", "reply", "isn't", "long"]


def test_log_odds_ranks_overrepresented_terms_first():
    target = Counter({"common": 1000, "planted": 200, "rare": 1})
    background = Counter({"common": 5000, "planted": 10, "rare": 1, "other": 800})
    ranked = log_odds_dirichlet(target, background)
    assert ranked.token.iloc[0] == "planted"
    assert ranked.set_index("token").z["other"] < 0


def test_derive_lexicon_recovers_planted_terms():
    target = ["alpha beta hxa gamma", "delta hxb alpha", "hxa hxb beta"] * 50
    background = ["alpha beta gamma delta", "beta gamma alpha delta"] * 200
    lex = derive_lexicon(target, background, top_k=2, min_count=5)
    assert set(lex.token) == {"hxa", "hxb"}
    assert lex.keep.all()


def test_lexicon_scoring_and_csv_curation(tmp_path):
    path = tmp_path / "lex.csv"
    path.write_text("token,keep\nhxa,True\ntopicword,False\n")
    lex = Lexicon.from_csv(path)
    assert lex.terms == frozenset({"hxa"})
    assert lex.score("hxa topicword hxa ok") == (4, 2, 1)
    assert lex.score("> hxa\nclean") == (1, 0, 0)
