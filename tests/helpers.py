from pathlib import Path

from agent.corpus import Diary, Entry, load_diary

SYNTHETIC = Path(__file__).resolve().parent.parent / "data" / "synthetic_diary.json"


def tiny_diary() -> Diary:
    return Diary("t", (
        Entry("2026-01-01", 8, 2, "Knee swollen and warm after the walk."),
        Entry("2026-01-02", 6, 4, "Did the exercises twice. Feeling steadier."),
        Entry("2026-01-03", 4, 6, "Walked without the stick, tired but pleased."),
    ))


def synthetic() -> Diary:
    return load_diary(SYNTHETIC)


def tool_use(id_: str, name: str, **inp) -> dict:
    return {"type": "tool_use", "id": id_, "name": name, "input": inp}


def reply(*blocks, tokens=(10, 5)) -> dict:
    return {"content": list(blocks), "stop_reason": "tool_use",
            "usage": {"input_tokens": tokens[0], "output_tokens": tokens[1]}}
