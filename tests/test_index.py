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


class FakeOllamaClient:
    """Stands in for `ollama.Client`: one vector per text, deliberately not normalised."""

    def __init__(self):
        self.calls = []

    def embed(self, model, input):
        self.calls.append(list(input))
        return {"embeddings": [[float(len(t)), 1.0, 0.0] for t in input]}


def test_ollama_embedder_batches_and_normalises():
    import numpy as np

    from finrag.index import OllamaEmbedder

    client = FakeOllamaClient()
    embedder = OllamaEmbedder("bge-m3", client=client, batch=2)
    vectors = embedder.embed_passages(["a", "bb", "ccc", "dddd", "eeeee"])
    assert [len(call) for call in client.calls] == [2, 2, 1]
    assert vectors.shape == (5, 3)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert embedder.embed_query("q").shape == (3,)
    assert embedder.name == "ollama:bge-m3"


class NamedFakeEmbedder(FakeEmbedder):
    name = "fake:test"


def test_index_remembers_its_embedder(chunks, tmp_path):
    import json

    HybridIndex.build(chunks, embedder=NamedFakeEmbedder()).save(tmp_path)
    assert json.loads((tmp_path / "meta.json").read_text())["embedder"] == "fake:test"
    assert HybridIndex.load(tmp_path, embedder=NamedFakeEmbedder()).uses_dense
    assert not HybridIndex.load(tmp_path, embedder=NamedFakeEmbedder(), dense=False).uses_dense


def test_vectors_of_unknown_origin_are_ignored(chunks, tmp_path):
    HybridIndex.build(chunks, embedder=FakeEmbedder()).save(tmp_path)  # no `name`
    assert not HybridIndex.load(tmp_path).uses_dense


def test_rebuilding_without_embeddings_removes_stale_vectors(chunks, tmp_path):
    HybridIndex.build(chunks, embedder=NamedFakeEmbedder()).save(tmp_path)
    HybridIndex.build(chunks).save(tmp_path)
    assert not (tmp_path / "embeddings.npy").exists()


def test_make_embedder_rejects_unknown_specs():
    import pytest

    from finrag.index import make_embedder

    for spec in ("bge-m3", "ollama:", "openai:text-embedding-3"):
        with pytest.raises(ValueError):
            make_embedder(spec)


def test_each_search_keeps_its_best_result(chunks):
    """Interleaving: BM25's first hit and the embeddings' first hit both make the top 2."""
    index = HybridIndex.build(chunks, embedder=FakeEmbedder())
    keywords_first = HybridIndex.build(chunks).search("émissions gaz effet serre", k=1)[0]
    hits = index.search("émissions gaz effet serre", k=2)
    assert keywords_first.chunk.id in [h.chunk.id for h in hits]
    assert any("salariés" in h.chunk.text for h in hits)  # the embeddings' favourite
    assert [h.score for h in hits] == [1.0, 1.0]


def test_missing_embedder_package_falls_back_to_keywords(chunks, tmp_path, monkeypatch):
    import finrag.index as index_module

    HybridIndex.build(chunks, embedder=NamedFakeEmbedder()).save(tmp_path)

    def no_package(spec):
        raise ImportError("No module named 'ollama'", name="ollama")

    monkeypatch.setattr(index_module, "make_embedder", no_package)
    loaded = HybridIndex.load(tmp_path)
    assert not loaded.uses_dense
    assert loaded.search("effectifs salariés")


def test_ollama_embedder_retries_a_dropped_connection():
    from finrag.index import OllamaEmbedder

    class FlakyClient(FakeOllamaClient):
        def embed(self, model, input):
            if not self.calls:
                self.calls.append("failed")
                raise ConnectionError("EOF")
            return super().embed(model, input)

    embedder = OllamaEmbedder("bge-m3", client=FlakyClient())
    embedder.retry_delays = (0.0, 0.0)
    assert embedder.embed_query("q").shape == (3,)


def test_ollama_embedder_gives_up_after_retries():
    import pytest

    from finrag.index import OllamaEmbedder

    class DeadClient:
        def embed(self, model, input):
            raise ConnectionError("Ollama is not running")

    embedder = OllamaEmbedder("bge-m3", client=DeadClient())
    embedder.retry_delays = (0.0, 0.0)
    with pytest.raises(ConnectionError):
        embedder.embed_query("q")
