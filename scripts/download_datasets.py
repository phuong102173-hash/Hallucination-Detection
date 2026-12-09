"""CLI script for downloading and normalizing HaluEval, TruthfulQA, and HallusionBench.

Run this script on Kaggle or in an environment with internet access.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import AppConfig
from src.data.dataset_manager import DatasetManager
from src.utils.logger import get_logger

logger = get_logger(__name__)

BENCHMARK_SOURCES: Dict[str, Dict[str, Any]] = {
    "halueval": {
        "hf_dataset": "pminervini/HaluEval",
        "hf_config": "qa_samples",
        "splits": ["data"],
        "raw_filename": "halueval_qa_samples.jsonl",
        "processed_filename": "halueval_normalized.jsonl",
    },
    "truthfulqa": {
        "hf_dataset": "truthfulqa/truthful_qa",
        "hf_config": "generation",
        "splits": ["validation"],
        "raw_filename": "truthfulqa_validation.jsonl",
        "processed_filename": "truthfulqa_normalized.jsonl",
    },
    "hallusionbench": {
        "hf_dataset": "lmms-lab-encoder/HallusionBench",
        "fallback_hf_datasets": ["lmms-lab/HallusionBench"],
        "hf_config": None,
        "splits": ["image", "non_image"],
        "raw_filename": "hallusionbench.jsonl",
        "processed_filename": "hallusionbench_normalized.jsonl",
    },
}


def _safe_image_name(raw_name: str, split_name: str, idx: int) -> str:
    stem = Path(raw_name).stem if raw_name else f"{split_name}_{idx}"
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("_") or f"{split_name}_{idx}"
    return f"{split_name}_{idx}_{safe}.png"


def _save_image_if_present(
    row: Dict[str, Any],
    images_dir: Path,
    project_root: Path,
    split_name: str,
    idx: int,
) -> str:
    img_obj = row.get("image")
    if img_obj is None:
        return ""
    images_dir.mkdir(parents=True, exist_ok=True)
    img_name = _safe_image_name(str(row.get("filename") or ""), split_name, idx)
    dest = images_dir / img_name

    if hasattr(img_obj, "save"):
        img_obj.save(dest)
    elif isinstance(img_obj, dict) and img_obj.get("bytes"):
        dest.write_bytes(img_obj["bytes"])
    elif isinstance(img_obj, (bytes, bytearray)):
        dest.write_bytes(bytes(img_obj))
    else:
        return ""

    try:
        return str(dest.relative_to(project_root)).replace("\\", "/")
    except ValueError:
        return str(dest).replace("\\", "/")


def download_hf_dataset(
    name: str,
    raw_dir: Path,
    project_root: Path,
    max_rows: int | None = None,
    halueval_config: str = "qa_samples",
    hallusion_repo: str | None = None,
) -> Path:
    try:
        from datasets import get_dataset_split_names, load_dataset
    except ImportError as exc:
        raise ImportError(
            "Cần cài đặt thư viện 'datasets' (pip install datasets) để tải benchmark từ Hugging Face."
        ) from exc

    spec = dict(BENCHMARK_SOURCES[name])
    if name == "halueval":
        spec["hf_config"] = halueval_config
        spec["raw_filename"] = f"halueval_{halueval_config}.jsonl"
    if name == "hallusionbench" and hallusion_repo:
        spec["hf_dataset"] = hallusion_repo

    candidates = [spec["hf_dataset"]] + list(spec.get("fallback_hf_datasets", []))
    selected_repo = candidates[0]
    available_splits: List[str] = []

    for repo_id in candidates:
        try:
            available_splits = (
                get_dataset_split_names(repo_id, spec["hf_config"])
                if spec["hf_config"]
                else get_dataset_split_names(repo_id)
            )
            selected_repo = repo_id
            break
        except Exception as exc:
            logger.warning("Không truy cập được %s: %s", repo_id, exc)

    target_splits = [s for s in spec["splits"] if not available_splits or s in available_splits]
    if not target_splits:
        target_splits = available_splits or spec["splits"]

    out_path = raw_dir / spec["raw_filename"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    images_dir = raw_dir / "hallusionbench_images"

    total_written = 0
    saved_images = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for split_name in target_splits:
            logger.info("Downloading %s (%s, config=%s, split=%s)...", name, selected_repo, spec["hf_config"], split_name)
            ds = (
                load_dataset(selected_repo, spec["hf_config"], split=split_name)
                if spec["hf_config"]
                else load_dataset(selected_repo, split=split_name)
            )
            if max_rows is not None:
                ds = ds.select(range(min(max_rows, len(ds))))

            for idx, row in enumerate(ds):
                row_dict = dict(row)
                image_rel_path = ""
                if name == "hallusionbench":
                    image_rel_path = _save_image_if_present(
                        row_dict,
                        images_dir=images_dir,
                        project_root=project_root,
                        split_name=split_name,
                        idx=idx,
                    )
                    if image_rel_path:
                        saved_images += 1
                clean_row = {k: v for k, v in row_dict.items() if k != "image"}
                clean_row["_hf_split"] = split_name
                clean_row["_hf_config"] = spec["hf_config"] or ""
                clean_row["split"] = split_name
                if image_rel_path:
                    clean_row["image_path"] = image_rel_path
                fh.write(json.dumps(clean_row, ensure_ascii=False, default=str) + "\n")
                total_written += 1

    logger.info("Saved %d raw records (%d images) to %s", total_written, saved_images, out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải và chuẩn hóa dataset benchmark Hallucination.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(BENCHMARK_SOURCES.keys()) + ["all"],
        default=["halueval", "truthfulqa", "hallusionbench"],
    )
    parser.add_argument("--max-rows", type=int, default=None, help="Giới hạn số dòng mỗi split (chỉ dùng chạy thử); mặc định tải đầy đủ.")
    parser.add_argument(
        "--halueval-config",
        default="qa_samples",
        choices=["qa_samples", "qa", "dialogue", "summarization"],
        help="Config của HaluEval (mặc định qa_samples).",
    )
    parser.add_argument(
        "--hallusion-repo",
        default=None,
        help="Override Hugging Face repo cho HallusionBench (mặc định lmms-lab-encoder/HallusionBench).",
    )
    args = parser.parse_args()

    cfg = AppConfig.load()
    mgr = DatasetManager(cfg)
    targets = list(BENCHMARK_SOURCES.keys()) if "all" in args.datasets else args.datasets

    for name in targets:
        raw_path = download_hf_dataset(
            name,
            cfg.raw_data_dir,
            project_root=cfg.project_root,
            max_rows=args.max_rows,
            halueval_config=args.halueval_config,
            hallusion_repo=args.hallusion_repo,
        )
        samples, report, proc_path = mgr.import_and_normalize(
            file_path=raw_path,
            dataset_type=name,
            output_name=BENCHMARK_SOURCES[name]["processed_filename"],
            preserve_official_splits=(name in {"truthfulqa", "hallusionbench"}),
        )
        print(
            f"[{name}] Chuẩn hóa {len(samples)} mẫu ({report.group_count} groups) -> {proc_path}\n"
            f"  Labels: {report.label_distribution} | Splits: {report.split_distribution}\n"
            f"  Pending: {report.pending_count} | Images: {report.image_count}"
        )


if __name__ == "__main__":
    main()
