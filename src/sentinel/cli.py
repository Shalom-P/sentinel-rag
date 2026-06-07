"""``sentinel`` command-line interface.

    sentinel generate            # write the deterministic synthetic event corpus
    sentinel info                # show the active backends
    sentinel query "..."         # grounded RAG answer
    sentinel agent "..."         # agentic answer (counts/breakdowns/retrieval)
    sentinel count --zone yard --event-type intrusion
    sentinel eval                # run the evaluation harness and print the table
    sentinel serve               # launch the FastAPI service
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, Optional

from .config import get_settings
from .schemas import Answer


def _print_answer(ans: Answer) -> None:
    print("\n" + ans.answer + "\n")
    if ans.used_tool:
        print(f"[tool: {ans.used_tool}]")
    if ans.citations:
        print("Sources:")
        for c in ans.citations:
            print(f"  [{c.marker}] {c.event_id}  {c.camera_id}/{c.zone}  {c.timestamp}  -> {c.frame_uri}")
    if ans.is_idk:
        print("(abstained — no sufficiently relevant context)")


def _build_filters(args) -> Dict[str, Any]:
    filt: Dict[str, Any] = {}
    if args.zone:
        filt["zone"] = args.zone
    if args.event_type:
        filt["event_type"] = args.event_type
    if args.date:
        filt["date"] = args.date
    if args.severity:
        filt["severity"] = args.severity
    return filt


def cmd_generate(args) -> None:
    from .ingestion.cv_pipeline import load_events
    from .pipeline import write_events

    settings = get_settings()
    events = load_events(settings)
    write_events(events, settings.events_path)
    print(f"Wrote {len(events)} events to {settings.events_path}")


def cmd_info(args) -> None:
    from .pipeline import RAGPipeline

    info = RAGPipeline.build(get_settings()).info()
    width = max(len(k) for k in info)
    for key, value in info.items():
        print(f"{key.rjust(width)} : {value}")


def cmd_query(args) -> None:
    from .pipeline import RAGPipeline

    pipeline = RAGPipeline.build(get_settings())
    ans = pipeline.query(args.question, mode=args.mode, top_k=args.top_k, auto_filter=not args.no_filter)
    _print_answer(ans)


def cmd_agent(args) -> None:
    from .pipeline import RAGPipeline

    pipeline = RAGPipeline.build(get_settings())
    ans = pipeline.agent_query(args.question, mode=args.mode, top_k=args.top_k)
    if args.trace and ans.meta.get("trace"):
        print("\n".join(ans.meta["trace"]))
    _print_answer(ans)


def cmd_count(args) -> None:
    from .pipeline import RAGPipeline

    pipeline = RAGPipeline.build(get_settings())
    filt = _build_filters(args)
    print(f"count={pipeline.count(filt)}  filters={filt}")


def cmd_eval(args) -> None:
    from .eval.harness import evaluate, format_markdown

    summary = evaluate(get_settings())
    print(format_markdown(summary))
    print(f"\nFull results written to {get_settings().eval_dir / 'results.json'}")


def cmd_serve(args) -> None:
    import uvicorn

    uvicorn.run("sentinel.api.app:app", host=args.host, port=args.port, reload=args.reload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sentinel", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("generate", help="write the synthetic event corpus to disk").set_defaults(func=cmd_generate)
    sub.add_parser("info", help="show active backends").set_defaults(func=cmd_info)

    q = sub.add_parser("query", help="grounded RAG answer")
    q.add_argument("question")
    q.add_argument("--mode", default="hybrid_rerank", choices=["dense", "hybrid", "hybrid_rerank"])
    q.add_argument("--top-k", type=int, default=None)
    q.add_argument("--no-filter", action="store_true", help="disable automatic metadata filtering")
    q.set_defaults(func=cmd_query)

    a = sub.add_parser("agent", help="agentic answer")
    a.add_argument("question")
    a.add_argument("--mode", default="hybrid_rerank", choices=["dense", "hybrid", "hybrid_rerank"])
    a.add_argument("--top-k", type=int, default=None)
    a.add_argument("--trace", action="store_true", help="print the ReAct trace")
    a.set_defaults(func=cmd_agent)

    c = sub.add_parser("count", help="exact event count for a filter")
    c.add_argument("--zone")
    c.add_argument("--event-type", dest="event_type")
    c.add_argument("--date")
    c.add_argument("--severity")
    c.set_defaults(func=cmd_count)

    sub.add_parser("eval", help="run the evaluation harness").set_defaults(func=cmd_eval)

    s = sub.add_parser("serve", help="launch the FastAPI service")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")
    s.set_defaults(func=cmd_serve)

    return parser


def main(argv: Optional[list] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
