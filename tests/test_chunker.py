from src.Indexor.Chunker.FileChunker.PythonChunker import PythonChunker
from src.Indexor.Chunker.FileChunker.MarkDownChunker import MarkDownChunker
from src.Indexor.Chunker.FileChunker.TextChunker import TextChunker
from src.Indexor.Chunker.Chunk import ChunkType, IdGenerator
from src.Indexor.Chunker.Tokenizer.TextTokenizer import TextTokenizer
from pathlib import Path

MAX_CHUNK_SIZE = 2000


def test_python_chunk_size_limit() -> None:
    chunker = PythonChunker(MAX_CHUNK_SIZE, IdGenerator())

    chunks = chunker.chunk(
        Path("src/Algorithm/Match.py")
    )
    assert all(
        chunk.end - chunk.start <= MAX_CHUNK_SIZE
        for chunk in chunks
    )


def test_python_chunk_limit_counts_source_characters(
        tmp_path: Path) -> None:
    source = "def f():\n    value = \"a very long string\"\n"
    path = tmp_path / "long.py"
    path.write_text(source)

    chunks = PythonChunker(10, IdGenerator()).chunk(path)

    assert len(chunks) > 1
    assert all(chunk.end - chunk.start <= 10 for chunk in chunks)


def test_markdown_chunk_limit_counts_source_characters(
        tmp_path: Path) -> None:
    source = "# Heading\nA paragraph with many words.\n"
    path = tmp_path / "long.md"
    path.write_text(source)

    chunks = MarkDownChunker(10, IdGenerator()).chunk(path)

    assert len(chunks) > 1
    assert all(chunk.end - chunk.start <= 10 for chunk in chunks)


def test_python_chunks_include_context_and_filename_tokens(
        tmp_path: Path) -> None:
    path = tmp_path / "DataLoader.py"
    path.write_text(
        "class DataLoader:\n    def load_data(self):\n        return 1\n"
    )

    chunks = PythonChunker(2000, IdGenerator()).chunk(path)

    assert chunks
    assert all("python" in chunk.tokens for chunk in chunks)
    assert all("code" in chunk.tokens for chunk in chunks)
    assert all("data" in chunk.tokens for chunk in chunks)
    assert all("loader" in chunk.tokens for chunk in chunks)
    assert any("class" in chunk.tokens for chunk in chunks)


def test_long_token_is_searchable_in_bounded_chunks(tmp_path: Path) -> None:
    long_name = "a" * 30
    path = tmp_path / "long.py"
    path.write_text(f"def f():\n    value = {long_name}\n")

    chunks = PythonChunker(10, IdGenerator()).chunk(path)

    assert chunks
    assert all(chunk.end - chunk.start <= 10 for chunk in chunks)
    assert any(long_name in chunk.tokens for chunk in chunks)


def test_markdown_preamble_is_indexed(tmp_path: Path) -> None:
    path = tmp_path / "preamble.md"
    path.write_text("searchable preamble\n# Heading\nbody\n")

    chunks = MarkDownChunker(2000, IdGenerator()).chunk(path)

    assert any("searchable" in chunk.tokens for chunk in chunks)


def test_python_module_statements_are_indexed(tmp_path: Path) -> None:
    path = tmp_path / "module.py"
    path.write_text(
        '"""module documentation"""\n'
        'MODULE_SETTING = "searchable setting"\n'
        "import pathlib\n"
    )

    chunks = PythonChunker(2000, IdGenerator()).chunk(path)

    assert chunks
    assert all(chunk.chunk_type == ChunkType.PYTHON_MODULE for chunk in chunks)
    assert any("searchable" in chunk.tokens for chunk in chunks)
    assert all("module" in chunk.tokens for chunk in chunks)


def test_python_chunks_preserve_source_frequency_and_unique_context(
        tmp_path: Path) -> None:
    path = tmp_path / "frequency.py"
    path.write_text(
        "def process():\n    return cache + cache\n",
        encoding="utf-8",
    )

    chunk = PythonChunker(200, IdGenerator()).chunk(path)[0]

    assert chunk.tokens.count("cache") == 2
    assert chunk.tokens.count("process") == 1
    assert chunk.tokens.count("python") == 1


def test_split_function_chunks_keep_function_context(tmp_path: Path) -> None:
    path = tmp_path / "loader.py"
    path.write_text(
        "def load_model():\n"
        '    first = "a long value that must be split"\n'
        '    second = "another long value that must be split"\n'
    )

    chunks = PythonChunker(20, IdGenerator()).chunk(path)

    assert len(chunks) > 1
    assert all("load_model" in chunk.tokens for chunk in chunks)
    assert all("load" in chunk.tokens for chunk in chunks)
    assert all("model" in chunk.tokens for chunk in chunks)


def test_split_class_method_chunks_keep_class_and_method_context(
        tmp_path: Path) -> None:
    path = tmp_path / "runner.py"
    path.write_text(
        "class ModelRunner:\n"
        "    def initialize_cache(self):\n"
        '        value = "a long value that must be split"\n'
        '        other = "another long value that must be split"\n'
    )

    chunks = PythonChunker(25, IdGenerator()).chunk(path)

    assert len(chunks) > 1
    assert all("modelrunner" in chunk.tokens for chunk in chunks)
    assert all("initialize_cache" in chunk.tokens for chunk in chunks)
    assert all("initialize" in chunk.tokens for chunk in chunks)
    assert all("cache" in chunk.tokens for chunk in chunks)


def test_markdown_oversized_chunks_overlap(tmp_path: Path) -> None:
    path = tmp_path / "overlap.md"
    path.write_text(" ".join(f"word{index}" for index in range(80)))

    chunks = MarkDownChunker(40, IdGenerator()).chunk(path)

    assert len(chunks) > 1
    assert all(chunk.end - chunk.start <= 40 for chunk in chunks)
    assert any(
        current.start < previous.end
        for previous, current in zip(chunks, chunks[1:])
    )


def test_markdown_overlap_handles_minimum_chunk_size(tmp_path: Path) -> None:
    path = tmp_path / "small.md"
    path.write_text("abcdefghij")

    chunks = MarkDownChunker(1, IdGenerator()).chunk(path)

    assert chunks
    assert all(chunk.end - chunk.start <= 1 for chunk in chunks)


def test_text_tokenizer_groups_paragraphs_and_preserves_source() -> None:
    source = "First paragraph.\nContinued line.\n\nSecond paragraph.\n"

    sections = TextTokenizer().parse(source)

    assert len(sections) == 2
    assert "".join(
        source[section.start:section.end] for section in sections
    ) == source
    assert sections[0].start == 0
    assert sections[-1].end == len(source)


def test_text_chunker_packs_paragraphs_and_adds_context(
        tmp_path: Path) -> None:
    source = "First paragraph.\n\nSecond paragraph."
    path = tmp_path / "plain-text.txt"
    path.write_text(source)

    chunks = TextChunker(100, IdGenerator()).chunk(path)

    assert len(chunks) == 1
    assert source[chunks[0].start:chunks[0].end] == source
    assert chunks[0].chunk_type is ChunkType.TEXT_SECTION
    assert "plain" in chunks[0].tokens
    assert "text" in chunks[0].tokens
    assert "second" in chunks[0].tokens


def test_text_chunker_splits_on_sentences_with_bounded_ranges(
        tmp_path: Path) -> None:
    source = "First sentence here. Second sentence here. Third sentence here."
    path = tmp_path / "sentences.txt"
    path.write_text(source)

    chunks = TextChunker(
        25, IdGenerator(), overlap_ratio=0.0
    ).chunk(path)

    assert len(chunks) > 1
    assert all(chunk.end - chunk.start <= 25 for chunk in chunks)
    assert all(
        source[chunk.start:chunk.end].rstrip().endswith(".")
        for chunk in chunks
    )
    assert chunks[0].start == 0
    assert chunks[-1].end == len(source)
    assert all(
        previous.end == current.start
        for previous, current in zip(chunks, chunks[1:])
    )


def test_text_chunker_overlap_ratio_is_configurable(
        tmp_path: Path) -> None:
    path = tmp_path / "overlap.txt"
    path.write_text("word " * 80, encoding="utf-8")

    chunks_10 = TextChunker(
        40, IdGenerator(), overlap_ratio=0.10
    ).chunk(path)
    chunks_15 = TextChunker(
        40, IdGenerator(), overlap_ratio=0.15
    ).chunk(path)
    chunks_none = TextChunker(
        40, IdGenerator(), overlap_ratio=0.0
    ).chunk(path)

    overlap_10 = chunks_10[0].end - chunks_10[1].start
    overlap_15 = chunks_15[0].end - chunks_15[1].start
    assert overlap_10 > 0
    assert overlap_15 > overlap_10
    assert all(
        chunk.end - chunk.start <= 40
        for chunk in [*chunks_10, *chunks_15]
    )
    assert chunks_none[0].end == chunks_none[1].start


def test_text_tokenizer_preserves_duplicate_term_frequency() -> None:
    tokenizer = TextTokenizer()

    assert tokenizer.tokenize("signal signal signal") == [
        "signal", "signal", "signal"
    ]
    assert tokenizer.tokenize_range(
        "signal signal signal", 0, len("signal signal signal")
    ) == ["signal", "signal", "signal"]


def test_text_chunks_preserve_source_frequency_and_unique_context(
        tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("signal signal signal", encoding="utf-8")

    chunk = TextChunker(100, IdGenerator()).chunk(path)[0]

    assert chunk.tokens.count("signal") == 3
    assert chunk.tokens.count("text") == 1


def test_markdown_heading_context_does_not_duplicate_source_frequency(
        tmp_path: Path) -> None:
    path = tmp_path / "heading.md"
    path.write_text("# Cache Cache\nBody text.\n", encoding="utf-8")

    chunk = MarkDownChunker(
        100, IdGenerator(), overlap_ratio=0.0
    ).chunk(path)[0]

    assert chunk.tokens.count("cache") == 2


def test_markdown_overlap_ratio_is_configurable(tmp_path: Path) -> None:
    path = tmp_path / "overlap.md"
    path.write_text("x" * 500, encoding="utf-8")

    chunks_10 = MarkDownChunker(
        40, IdGenerator(), overlap_ratio=0.10
    ).chunk(path)
    chunks_15 = MarkDownChunker(
        40, IdGenerator(), overlap_ratio=0.15
    ).chunk(path)
    chunks_none = MarkDownChunker(
        40, IdGenerator(), overlap_ratio=0.0
    ).chunk(path)

    assert chunks_10[0].end - chunks_10[1].start == 4
    assert chunks_15[0].end - chunks_15[1].start == 6
    assert chunks_none[0].end == chunks_none[1].start


def test_text_chunker_keeps_long_tokens_searchable(
        tmp_path: Path) -> None:
    long_token = "unbrokenidentifier"
    path = tmp_path / "long.txt"
    path.write_text(long_token)

    chunks = TextChunker(5, IdGenerator()).chunk(path)

    assert len(chunks) > 1
    assert all(chunk.end - chunk.start <= 5 for chunk in chunks)
    assert all(long_token in chunk.tokens for chunk in chunks)
