"""CLI entry point for local configuration and explicit CSV operations."""

import argparse
import csv
import json
from pathlib import Path

from .config import load_settings
from .data import inspect_csv, preprocess_csv
from .runtime import configure_logging, seed_everything


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("config", help="Show resolved settings; creates no directories")
    for name in ("check", "preprocess"):
        command = commands.add_parser(name)
        command.add_argument("input", type=Path)
        command.add_argument("--text-column", required=True)
        command.add_argument("--label-column")
        if name == "preprocess":
            command.add_argument("--output", type=Path, required=True)
    analyze = commands.add_parser("analyze", help="Analyze one review with a local trained BERT model")
    analyze.add_argument("review")
    analyze.add_argument("--model-dir", type=Path)
    analyze.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    logger = configure_logging()
    try:
        settings = load_settings()
        logger = configure_logging(settings.log_level)
        seed_everything(settings.seed)
        if args.command == "config":
            result = vars(settings)
        elif args.command == "analyze":
            from .analysis import analyze_reviews, validate_review
            from .overall import DEFAULT_RUN, OverallPredictor

            validate_review(args.review)
            model = OverallPredictor(args.model_dir or DEFAULT_RUN, args.device)
            result = analyze_reviews(model, [args.review])[0]
        elif args.command == "check":
            result = inspect_csv(args.input, args.text_column, args.label_column)
        else:
            result = preprocess_csv(args.input, args.output, args.text_column,
                                    args.label_column, settings.raw_dir, settings.processed_dir)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    except (OSError, ValueError, csv.Error) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
