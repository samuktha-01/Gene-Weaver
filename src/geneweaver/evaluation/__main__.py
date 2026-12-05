"""CLI entrypoint for `python -m geneweaver.evaluation`."""

from geneweaver.evaluation.batch_runner import main

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
