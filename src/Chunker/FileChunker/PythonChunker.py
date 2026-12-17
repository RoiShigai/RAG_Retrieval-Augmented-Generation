from ..Chunk import Chunk, IdGenerator, ChunkType
from ..Tokenizer.PythonTokenizer import PythonTokenizer
from .FileChunker import FileChunker
from ..RangeSplitter import split_source_ranges
from typing import List, Tuple
from pathlib import Path
import ast

from ..Tokenizer.TokenNormalizer import add_context_tokens


class PythonChunker(FileChunker):
    """
    Chunker Class for the Python .py files

    This class will chunk a given python file into retrievable
        chunks, the method used to chunk python file is mean
        to store the semantic value of each method/function/class
        composing the file using the AST Python lib.
    A tiny chunk size can destroy the semantic value of the chunks,
        making the retriavable chances harder.
    """

    def __init__(self, chunk_size: int, id_generator: IdGenerator) -> None:
        """
        Init method of the PythonFileCHunker class,
            This method create an instance of the PythonTokenizer

        Args:
            chunk_size: Maximum number of source characters in a chunk.
            id_generator: Generator used to assign chunk identifiers.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        self.__id_generator = id_generator
        self.__max_chunk_size = chunk_size

    def chunk(self, path: Path) -> List[Chunk]:
        """
        Chunking method for Python source file.

        This method will convert the file an python ast tree,
            check each node if it is a function Definition or a class.
            Then will convert each of this into retrieveable chunks.

        This method is mean to store the semantic and logic of python code
            using the Python ast lib, but with a tiny max_chunk value
            it will break all of the semantic.

        Parameters:
            path: Path | the path object of the corresponding python file.

        Return:
            List[Chunk]
        """
        source: str = path.read_text()
        tree = ast.parse(source)
        chunks: List[Chunk] = []
        offset = self.__line_offset(source)

        self.__tokenizer = PythonTokenizer()
        self.__tokenizer.tokenize_file(source, offset)
        module_nodes: List[ast.stmt] = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                chunks.extend(
                    self.__chunk_module_statements(
                        path, source, offset, module_nodes
                    )
                )
                module_nodes = []
                chunks.extend(
                    self.__chunk_class(
                        path, source, node, offset, None
                    )
                )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                chunks.extend(
                    self.__chunk_module_statements(
                        path, source, offset, module_nodes
                    )
                )
                module_nodes = []
                chunks.extend(
                    self.__chunk_function(
                        path, source, node, offset, None
                    )
                )
            else:
                module_nodes.append(node)
        chunks.extend(
            self.__chunk_module_statements(path, source, offset, module_nodes)
        )
        return chunks

    def __chunk_module_statements(
            self,
            path: Path,
            source: str,
            offset: List[int],
            nodes: List[ast.stmt]) -> List[Chunk]:
        """Chunk consecutive top-level statements as module content."""
        chunks: List[Chunk] = []
        if not nodes:
            return chunks
        current_start, current_end = self.__node_range(offset, nodes[0])
        for node in nodes[1:]:
            _, statement_end = self.__node_range(offset, node)
            if self.__fits_character_limit(
                    source, current_start, statement_end):
                current_end = statement_end
                continue
            chunks.extend(self.__range_chunks(
                path, source, current_start, current_end,
                ChunkType.PYTHON_MODULE, None
            ))
            current_start = self.__node_range(offset, node)[0]
            current_end = statement_end
        chunks.extend(self.__range_chunks(
            path, source, current_start, current_end,
            ChunkType.PYTHON_MODULE, None
        ))
        return chunks

    def __chunk_function(
            self,
            path: Path,
            source: str,
            node: ast.FunctionDef | ast.AsyncFunctionDef,
            offset: List[int],
            parent_id: int | None = None) -> List[Chunk]:
        """
        Take the input function node and return a list of chunk representing it
        """
        start, end = self.__node_range(offset, node)

        if self.__fits_character_limit(source, start, end):
            tokens = self.__tokenizer.tokens_for_range(start, end)
            return [
                Chunk(
                    id=self.__id_generator.next(),
                    file_path=path,
                    start=start,
                    end=end,
                    tokens=add_context_tokens(
                        tokens, path.name, "function",
                        structural_names=[node.name]
                    ),
                    chunk_type=ChunkType.PYTHON_FUNCTION,
                    parent_id=parent_id
                )
            ]
        return self.__split_function(path, source, offset, node)

    def __split_function(
            self,
            path: Path,
            source: str,
            offset: List[int],
            node: ast.FunctionDef | ast.AsyncFunctionDef,
            parent_id: int | None = None) -> List[Chunk]:
        """Try to split a function node by statement into multiple chunks."""
        chunks: List[Chunk] = []

        if not node.body:
            start, end = self.__node_range(offset, node)
            return self.__range_chunks(
                path, source, start, end,
                ChunkType.PYTHON_FUNCTION, parent_id, [node.name]
            )
        current_start = None
        current_end = None
        for statement in node.body:
            statement_start, statement_end = self.__node_range(
                offset,
                statement
            )
            if current_start is None:
                current_start = statement_start
                current_end = statement_end
                continue

            if self.__fits_character_limit(
                    source, current_start, statement_end):
                current_end = statement_end
                continue

            if current_end is not None:
                chunks.extend(
                    self.__range_chunks(
                        path, source, current_start, current_end,
                        ChunkType.PYTHON_FUNCTION, parent_id,
                        [node.name]
                    )
                )
                current_start = statement_start
                current_end = statement_end

        if current_start is not None and current_end is not None:
            chunks.extend(
                self.__range_chunks(
                    path, source, current_start, current_end,
                    ChunkType.PYTHON_FUNCTION, parent_id,
                    [node.name]
                )
            )
        return chunks

    def __chunk_class(
            self,
            file_path: Path,
            source: str,
            node: ast.ClassDef,
            offset: List[int],
            parent_id: int | None = None) -> List[Chunk]:
        """
        Return a list of Chunk representing a class from a python file
        """
        start, end = self.__node_range(offset, node)

        if self.__fits_character_limit(source, start, end):
            tokens = self.__tokenizer.tokens_for_range(start, end)
            return [
                Chunk(
                    id=self.__id_generator.next(),
                    file_path=file_path,
                    start=start,
                    end=end,
                    tokens=add_context_tokens(
                        tokens, file_path.name, "class",
                        structural_names=[node.name]
                    ),
                    chunk_type=ChunkType.PYTHON_CLASS,
                    parent_id=parent_id
                )
            ]
        return self.__split_class(
            file_path,
            source,
            offset,
            node,
            self.__id_generator.next()
        )

    def __split_class(
            self,
            path: Path,
            source: str,
            offset: List[int],
            node: ast.ClassDef,
            parent_id: int | None = None) -> List[Chunk]:
        """ Return a List of Chunk representing the class """
        chunks: List[Chunk] = []
        current_start: int | None = None
        current_end: int | None = None
        current_names: List[str] = []

        for child in node.body:
            child_start, child_end = self.__node_range(
                offset,
                child
            )
            if current_start is None:
                current_start = child_start
                current_end = child_end
                current_names = [node.name, *self.__node_names(child)]
                continue
            if self.__fits_character_limit(
                    source, current_start, child_end):
                current_end = child_end
                current_names.extend(self.__node_names(child))
                continue

            if current_end is None:
                continue
            chunks.extend(
                self.__range_chunks(
                    path, source, current_start, current_end,
                    ChunkType.PYTHON_CLASS_PART, parent_id,
                    current_names
                )
            )
            current_start = child_start
            current_end = child_end
            current_names = [node.name, *self.__node_names(child)]

        if current_start is not None and current_end is not None:
            chunks.extend(
                self.__range_chunks(
                    path, source, current_start, current_end,
                    ChunkType.PYTHON_CLASS_PART, parent_id,
                    current_names
                )
            )
        return chunks

    def __fits_character_limit(
            self, source: str, start: int, end: int) -> bool:
        """Return whether a source range fits within the configured limit.

        Args:
            source: Complete source text.
            start: Inclusive source character offset.
            end: Exclusive source character offset.

        Returns:
            ``True`` when the candidate contains at most the configured number
            of source characters.
        """
        return end - start <= self.__max_chunk_size

    def __range_chunks(
            self,
            path: Path,
            source: str,
            start: int,
            end: int,
            chunk_type: ChunkType,
            parent_id: int | None,
            structural_names: List[str] | None = None) -> List[Chunk]:
        """Create one chunk, falling back to source lines when necessary."""
        kind = self.__chunk_kind(chunk_type)
        if self.__fits_character_limit(source, start, end):
            return [Chunk(
                id=self.__id_generator.next(),
                file_path=path,
                start=start,
                end=end,
                tokens=add_context_tokens(
                    self.__tokenizer.tokens_for_range(start, end),
                    path.name,
                    kind,
                    structural_names=structural_names,
                ),
                chunk_type=chunk_type,
                parent_id=parent_id
            )]

        chunks: List[Chunk] = []
        for chunk_start, chunk_end in split_source_ranges(
                source, start, end, self.__max_chunk_size):
            chunks.append(Chunk(
                id=self.__id_generator.next(),
                file_path=path,
                start=chunk_start,
                end=chunk_end,
                tokens=add_context_tokens(
                    self.__tokenizer.tokens_for_range(
                        chunk_start, chunk_end
                    ),
                    path.name,
                    kind,
                    structural_names=structural_names,
                ),
                chunk_type=chunk_type,
                parent_id=parent_id
            ))
        return chunks

    def __chunk_kind(self, chunk_type: ChunkType) -> str:
        """Return the context kind for a Python chunk type."""
        if chunk_type == ChunkType.PYTHON_CLASS_PART:
            return "class"
        if chunk_type == ChunkType.PYTHON_MODULE:
            return "module"
        return "function"

    def __node_names(self, node: ast.stmt) -> List[str]:
        """Return structural names carried by a statement."""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            return [node.name]
        return []

    def __statement_children(
        self,
        node: ast.AST,
    ) -> list[ast.stmt]:
        """
        Utils to check what type of node is evaluated
            during recursive chunking for tiny max_chunk
        """
        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        ):
            return list(node.body)
        if isinstance(node, ast.If):
            return [
                *node.body,
                *node.orelse,
            ]
        if isinstance(node, (ast.For, ast.AsyncFor)):
            return [
                *node.body,
                *node.orelse,
            ]
        if isinstance(node, (ast.While,)):
            return [
                *node.body,
                *node.orelse,
            ]
        if isinstance(node, ast.With):
            return list(node.body)
        if isinstance(node, ast.AsyncWith):
            return list(node.body)
        if isinstance(node, ast.Try):
            return [
                *node.body,
                *[
                    stmt
                    for handler in node.handlers
                    for stmt in handler.body
                ],
                *node.orelse,
                *node.finalbody,
            ]
        return []

    def __line_offset(self, source: str) -> List[int]:
        """ List the offsets of each line """
        offset: List[int] = [0]

        for line in source.splitlines(keepends=True):
            offset.append(offset[-1] + len(line))
        return offset

    def __get_offset(self, offsets: List[int], line: int, column: int) -> int:
        """ Return the char position of the beginning statement """
        return offsets[line - 1] + column

    def __node_range(
            self,
            offset: List[int],
            node: ast.stmt) -> Tuple[int, int]:
        """ Return the start and end char position of the node """
        if node.end_lineno is None or node.end_col_offset is None:
            raise ValueError("AST node has no end position")
        start = self.__get_offset(offset, node.lineno, node.col_offset)
        end = self.__get_offset(offset, node.end_lineno, node.end_col_offset)

        return start, end
