from dataclasses import dataclass
from typing import List

from .TokenNormalizer import tokenize_range, tokenize_text


@dataclass
class TextSection:
    """Source offsets for one or more related text paragraphs.

    Attributes:
        start: Inclusive offset into the original source.
        end: Exclusive offset into the original source.
    """

    start: int
    end: int


class TextTokenizer:
    """Parse plain text into paragraph ranges and normalized search tokens."""

    def tokenize(self, source: str) -> List[str]:
        """Return unique normalized tokens from a text string.

        Args:
            source: Text to tokenize.

        Returns:
            Normalized tokens in their original order.
        """
        return list(dict.fromkeys(tokenize_text(source)))

    def tokenize_range(self, source: str, start: int, end: int) -> List[str]:
        """Tokenize a source range while retaining identifiers at its edges.

        Args:
            source: Complete source text.
            start: Inclusive source character offset.
            end: Exclusive source character offset.

        Returns:
            Unique normalized tokens intersecting the requested range.
        """
        return list(dict.fromkeys(tokenize_range(source, start, end)))

    def parse(self, source: str) -> List[TextSection]:
        """Return contiguous source ranges grouped by blank-line paragraphs.

        Args:
            source: Complete plain-text file contents.

        Returns:
            Contiguous paragraph ranges covering the source when it has text.
        """
        sections: List[TextSection] = []
        section_start = 0
        has_content = False
        blank_start: int | None = None
        offset = 0

        for line in source.splitlines(keepends=True):
            if line.strip():
                if blank_start is not None:
                    sections.append(TextSection(section_start, blank_start))
                    section_start = blank_start
                    blank_start = None
                has_content = True
            elif has_content and blank_start is None:
                blank_start = offset
            offset += len(line)

        if has_content:
            sections.append(TextSection(section_start, len(source)))
        return sections
