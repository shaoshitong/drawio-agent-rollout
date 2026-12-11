"""Curriculum-ordered dataset for MeanFlow DMD v6 distillation (with outlier filter)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from PIL import Image
from torch.utils.data import Dataset


def _parse_canvas(raw_canvas: Any, fallback: tuple[int, int] = (0, 0)) -> list[int]:
    if isinstance(raw_canvas, dict) and "width" in raw_canvas and "height" in raw_canvas:
        return [int(round(raw_canvas["width"])), int(round(raw_canvas["height"]))]
    if isinstance(raw_canvas, (list, tuple)) and len(raw_canvas) == 2:
        return [int(round(raw_canvas[0])), int(round(raw_canvas[1]))]
    return [int(fallback[0]), int(fallback[1])]


class MeanFlowDistillDataset(Dataset):
    """Map-style dataset yielding lossless RGB PIL image + exact SFT chat prompt."""

    def __init__(
        self,
        jsonl_path: str | Path,
        processor: Any,
        enable_thinking: bool = True,
        sort_by_complexity: bool = False,
        lpt_window_size: int = 0,
        max_objects: int | None = None,
        data_root: str | Path | None = None,
    ) -> None:
        base_root = Path(
            data_root or os.environ.get("RL_DATA_ROOT") or Path(jsonl_path).resolve().parent
        )
        raw_rows: list[dict[str, Any]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    raw_rows.append(json.loads(line))

        normalized: list[dict[str, Any]] = []
        filtered_out = 0
        for row in raw_rows:
            num_nodes = int(row.get("num_nodes", row.get("num_vertices", 0)))
            num_edges = int(row.get("num_edges", 0))
            if max_objects is not None and (num_nodes + num_edges) > max_objects:
                filtered_out += 1
                continue

            episode_id = str(row.get("episode_id") or row["id"])
            prompt_text = str(row["prompt_text"])
            user_msg = {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image"},
                ],
            }
            formatted = processor.apply_chat_template(
                [user_msg],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            messages_chat = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {"url": ""}},
                    ],
                }
            ]
            normalized.append(
                {
                    "episode_id": episode_id,
                    "image_path": str(
                        Path(row["image_path"])
                        if Path(str(row["image_path"])).is_absolute()
                        else (base_root / str(row["image_path"]))
                    ),
                    "gold_xml_path": (
                        str(
                            Path(row["gold_xml_path"])
                            if Path(str(row["gold_xml_path"])).is_absolute()
                            else (base_root / str(row["gold_xml_path"]))
                        )
                        if row.get("gold_xml_path")
                        else ""
                    ),
                    "gold_ir_text": str(row.get("ir_text") or ""),
                    "canvas": _parse_canvas(row.get("canvas")),
                    "num_nodes": num_nodes,
                    "num_edges": num_edges,
                    "messages": formatted,
                    "messages_chat": messages_chat,
                }
            )

        if max_objects is not None:
            print(
                f"[MeanFlowDistillDataset] kept {len(normalized)}/{len(raw_rows)} rows "
                f"(filtered {filtered_out} with num_nodes+num_edges > {max_objects})",
                flush=True,
            )

        if sort_by_complexity:
            normalized.sort(
                key=lambda r: (r["num_nodes"] + r["num_edges"], r["episode_id"])
            )
            if lpt_window_size > 1:
                reordered: list[dict[str, Any]] = []
                for start in range(0, len(normalized), lpt_window_size):
                    window = normalized[start : start + lpt_window_size]
                    window.sort(
                        key=lambda r: (-(r["num_nodes"] + r["num_edges"]), r["episode_id"])
                    )
                    reordered.extend(window)
                normalized = reordered
        self.rows = normalized

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        with Image.open(row["image_path"]) as im:
            img = im.convert("RGB")
            w, h = img.size
        canvas = row["canvas"] if row["canvas"][0] > 0 and row["canvas"][1] > 0 else [w, h]
        return {
            "messages": row["messages"],
            "messages_chat": row["messages_chat"],
            "images": [img],
            "episode_id": row["episode_id"],
            "image_path": row["image_path"],
            "gold_xml_path": row["gold_xml_path"],
            "gold_ir_text": row["gold_ir_text"],
            "canvas": canvas,
            "num_nodes": row["num_nodes"],
            "num_edges": row["num_edges"],
        }
