from finrag.index import HybridIndex, tokenize


def test_tokenize_strips_accents_and_stopwords():
    assert tokenize("Les effectifs de l'Entreprise à Créteil") == [
        "effectifs",
        "entreprise",
        "creteil",
    ]


def test_search_finds_the_right_page(index):
    hits = index.search("Quel est le chiffre d'affaires consolidé ?", k=3)
    assert hits[0].chunk.page == 2
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_search_matches_without_accents(index):
    hits = index.search("emissions gaz effet serre", k=1)
    assert hits[0].chunk.page == 4


def test_company_filter(index):
    hits = index.search("chiffre d'affaires", k=5, company="Autre Groupe")
    assert hits and all(h.chunk.company == "Autre Groupe" for h in hits)
    assert index.search("chiffre d'affaires", company="Inconnue") == []


def test_no_keyword_match_returns_nothing(index):
    assert index.search("zzzz qqqq") == []


def test_save_and_load_roundtrip(index, tmp_path):
    index.save(tmp_path)
    loaded = HybridIndex.load(tmp_path)
    assert loaded.chunks == index.chunks
    query = "effectifs salariés"
    assert [h.chunk.id for h in loaded.search(query)] == [h.chunk.id for h in index.search(query)]


class FakeEmbedder:
    """Puts every chunk mentioning 'salariés' close to any query: proves dense results are fused."""

    def embed_passages(self, texts):
        import numpy as np

        return np.array([[1.0, 0.0] if "salariés" in t else [0.0, 1.0] for t in texts])

    def embed_query(self, text):
        import numpy as np

        return np.array([1.0, 0.0])


def test_dense_ranking_is_fused(chunks):
    index = HybridIndex.build(chunks, embedder=FakeEmbedder())
    hits = index.search("personnel", k=2)  # no keyword match: only the dense ranking speaks
    assert hits and "salariés" in hits[0].chunk.text
