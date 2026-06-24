"""CLI: run evaluation benchmark.

Usage:
    python scripts/run_eval.py --query-file data/eval/queries.jsonl
    python scripts/run_eval.py --query-file data/eval/queries.jsonl --strategy hybrid_region
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from segrag.core.config import get_settings
from segrag.core.logging import get_logger, setup_logging
from segrag.db import init_db, init_engine
from segrag.evaluation.run_benchmark import format_report, run_benchmark


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Seg-RAG evaluation benchmark")
    p.add_argument("--query-file", default="data/eval/queries.jsonl")
    p.add_argument("--strategy", default=None, help="single strategy; omit for all three")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--output-dir", default="data/eval")
    return p.parse_args()


async def main_async() -> int:
    setup_logging()
    log = get_logger("scripts.run_eval")
    args = parse_args()

    settings = get_settings()
    settings.paths.ensure()
    init_engine(settings.database_url)
    await init_db()

    strategies = [args.strategy] if args.strategy else None
    results = await run_benchmark(
        args.query_file,
        top_k=args.top_k,
        strategies=strategies,
    )

    if not results:
        log.error("eval.no_results")
        return 1

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = format_report(results, ts)
    report_path = out_dir / f"report_{ts}.md"
    report_path.write_text(report, encoding="utf-8")
    log.info("eval.report_saved", path=str(report_path))
    print(report)

    json_path = out_dir / f"results_{ts}.json"
    json_path.write_text(
        json.dumps(
            [
                {
                    "strategy": r.strategy,
                    "recall_at_1": r.recall_at_1,
                    "recall_at_5": r.recall_at_5,
                    "recall_at_10": r.recall_at_10,
                    "mrr": r.mrr,
                    "ndcg_at_10": r.ndcg_at_10,
                    "region_localization_rate": r.region_localization_rate,
                    "avg_latency_ms": r.avg_latency_ms,
                    "n_queries": r.n_queries,
                }
                for r in results
            ],
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    log.info("eval.json_saved", path=str(json_path))
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(main_async()))


if __name__ == "__main__":
    main()
