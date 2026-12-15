from src.Indexor.Chunker.Tokenizer.MarkDownTokenizer import MarkDownTokenizer
from src.Indexor.Chunker.Tokenizer.PythonTokenizer import PythonTokenizer
from src.Indexor.Chunker.Tokenizer.TokenNormalizer import (
    normalize_identifier,
    tokenize_range,
)


def test_tokenize_01():
    tokenizer = MarkDownTokenizer()
    result = tokenizer.tokenize(
        "test_variable"
    )

    assert ["test_variable", "test", "variable"] == result


def test_tokenize_02():
    tokenizer = MarkDownTokenizer()
    result = tokenizer.tokenize(
        "this a string that is being tested"
    )

    assert ["this", "a", "string", "that", "is", "being", "tested"] == result


def test_tokenize_03():
    tokenizer = MarkDownTokenizer()
    result = tokenizer.tokenize("")

    assert [] == result


def test_tokenize_04():
    tokenizer = MarkDownTokenizer()
    result = tokenizer.tokenize(
        "this\nis\nmulti\nline"
    )

    assert ["this", "is", "multi", "line"] == result


def test_tokenize_05():
    tokenizer = MarkDownTokenizer()
    result = tokenizer.tokenize(
        "this56 a string67 that 555 is being tested"
    )

    assert [
        "this56", "this", "56", "a", "string67", "string", "67",
        "that", "555", "is", "being", "tested",
    ] == result


def test_tokenize_range_keeps_identifiers_crossing_range_edges() -> None:
    source = "before superLongIdentifier after"
    start = source.index("Long") + 1
    end = source.index("Identifier") + 3

    assert tokenize_range(source, start, end) == normalize_identifier(
        "superLongIdentifier"
    )


def test_python_tokenizer_01():
    tokenizer = PythonTokenizer()
    result = tokenizer.tokenize(
        "def my_function(x): return x"
    )
    assert ["my_function", "my", "function", "x", "x"] == result


def test_python_tokenizer_02():
    tokenizer = PythonTokenizer()
    result = tokenizer.tokenize(
        "x = 42"
    )
    assert ["x", "42"] == result


def test_python_file_tokenizer_keeps_numbers_and_strings() -> None:
    tokenizer = PythonTokenizer()
    source = (
        'value = 42\nmessage = "searchable message"\n'
    )
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))

    tokenizer.tokenize_file(source, offsets)

    tokens = tokenizer.tokens_for_range(0, len(source))
    assert "42" in tokens
    assert "searchable" in tokens
    assert "message" in tokens


def test_python_tokenizer_03():
    tokenizer = PythonTokenizer()
    SOURCE = '''
        class Example:
            def configure(self):
                if True:
                    return

            def build_extensions(self):
                pass
        '''
    result = tokenizer.tokenize(SOURCE)
    print(f"result: {result}")
    assert isinstance(result, list)
