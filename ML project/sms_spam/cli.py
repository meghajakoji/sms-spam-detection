"""Command-line interface for training and advisory predictions."""

import argparse
import sys
from pathlib import Path

from sms_spam.model import classify, load_model, train_model


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sms-spam",
        description="Train and run an advisory-only SMS spam classifier.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="train and save a model")
    train_parser.add_argument("--data", required=True, type=Path, help="training CSV")
    train_parser.add_argument("--model", required=True, type=Path, help="output model")

    predict_parser = commands.add_parser("predict", help="classify SMS messages")
    predict_parser.add_argument("--model", required=True, type=Path, help="saved model")
    source = predict_parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="single SMS message")
    source.add_argument("--file", type=Path, help="UTF-8 file with one message per line")
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "train":
            metrics = train_model(args.data, args.model)
            print(f"Model saved to {args.model}")
            if metrics["accuracy"] is not None:
                print(f"Holdout accuracy: {metrics['accuracy']:.3f}")
            print(metrics["report"])
            return 0

        model = load_model(args.model)
        if args.text is not None:
            messages = [args.text]
        else:
            try:
                messages = args.file.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError) as exc:
                raise ValueError(f"Unable to read message file '{args.file}': {exc}") from exc
            messages = [message.strip() for message in messages if message.strip()]
        if not messages:
            raise ValueError("No non-empty SMS messages to classify.")

        for message, result in zip(messages, classify(model, messages)):
            print(f"Message: {message}")
            print(f"Advisory: {result['advisory']} ({result['label']})")
            print(f"Class probability: {result['confidence']:.1%}")
            print("Delivery action: none (advisory-only mode)\n")
        return 0
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
