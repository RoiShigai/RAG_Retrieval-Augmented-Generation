from pathlib import Path
from pydantic import BaseModel
from typing import Any
import json


def load_json_file(file: Path) -> dict[str, Any]:
    """Open, read, and return the content of a JSON object file.

    Args:
        file: JSON file path.

    Returns:
        Parsed JSON object.
    """
    with file.open("r", encoding="utf-8") as f:
        content = json.load(f)
    if not isinstance(content, dict):
        raise ValueError("JSON file must contain an object")
    return content


def create_json_file(
        file_path: Path,
        content: list[BaseModel],
        k: int = 10,
        ) -> None:
    """Write dataset search results using the existing output format.

    Args:
        file_path: Destination JSON path.
        content: Search results to serialize.
        k: Number of sources requested per question.
    """
    data = [model.model_dump(mode="json") for model in content]
    final = {"search_results": data, "k": k}
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as f:
        json.dump(final, f, indent=4, ensure_ascii=False)
    print(f"content save in {file_path}")


def create_answer_json_file(
        file_path: Path,
        content: list[BaseModel],
        k: int,
        ) -> None:
    """Store answer models using the answer-dataset JSON contract."""
    data = [model.model_dump(mode="json") for model in content]
    final: dict[str, object] = {"answer_response": data, "k": k}
    file_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = file_path.with_name(f".{file_path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        print(f"storing answer in: '{file_path}'")
        json.dump(final, file, indent=4, ensure_ascii=False)
    temporary_path.replace(file_path)
