"""
Run the document mentions classifier (Q2994) over a set of documents.

The classifier is loaded from W&B, which needs access to the production AWS account.
English passages are read from Snowflake, or with ``--source pipeline`` from the S3 files
that the inference pipeline runs on. Predictions are written to one CSV per document
under ``data/policy-mentions-classifier/outputs/``.

    uv run python experiments/policy-mentions-classifier/predict.py --document-id <id>
    uv run python experiments/policy-mentions-classifier/predict.py --document-slug <slug>
    uv run python experiments/policy-mentions-classifier/predict.py \
        --ids-file experiments/policy-mentions-classifier/inputs/fus-609.txt \
        --combined-output data/policy-mentions-classifier/fus-609/bert.parquet
"""

import json
import os
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import typer
from botocore.exceptions import ClientError
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from knowledge_graph.classifier.bert_based import BertBasedClassifier
from knowledge_graph.cloud import AwsEnv, get_s3_client
from knowledge_graph.config import aws_region, data_dir
from knowledge_graph.operations.snowflake import connect_to_snowflake
from knowledge_graph.wandb_helpers import load_classifier_from_wandb

console = Console()
app = typer.Typer()

CLASSIFIER_WANDB_PATH = "climatepolicyradar/Q2994/a53kkr4y:v0"

DOCUMENTS_TABLE = "PRODUCTION.PUBLISHED.PIPELINE_DOCUMENTS"
PASSAGES_TABLE = "PRODUCTION.PUBLISHED.PASSAGES"
MINIMUM_TEXT_CHARS = 20

# Where the production inference deployment reads documents from
PIPELINE_BUCKET = "cpr-prod-data-pipeline-cache"
PIPELINE_PREFIX = "embeddings_input_v2"

BATCH_SIZE = 100

# Overrides the classifier's own threshold. Kept low because BERT is only a cost filter
# ahead of the LLM, so recall matters more than precision.
THRESHOLD = 0.5

OUTPUT_DIR = data_dir / "policy-mentions-classifier" / "outputs"


class Source(str, Enum):
    """Where to read passages from."""

    snowflake = "snowflake"
    pipeline = "pipeline"


def load_classifier(wandb_path: str) -> BertBasedClassifier:
    """Load the classifier from W&B."""
    console.print(f"Loading classifier from W&B: [bold white]{wandb_path}[/]")
    classifier = load_classifier_from_wandb(wandb_path)
    if not isinstance(classifier, BertBasedClassifier):
        raise typer.BadParameter(
            f"Expected a BertBasedClassifier at {wandb_path}, got {classifier.name}"
        )
    console.print(f"✅ Loaded {classifier} on [bold yellow]{classifier.device}[/]")
    return classifier


def read_ids_file(path: Path) -> list[str]:
    """Read one document ID per line, ignoring blank lines and ``#`` comments."""
    ids = [
        doc_id
        for line in path.read_text().splitlines()
        if (doc_id := line.split("#", 1)[0].strip())
    ]
    return list(dict.fromkeys(ids))


def _parse_array(value) -> list:
    """Coerce a Snowflake ARRAY/VARIANT value (a JSON string in pandas) to a list."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return [value]
    return parsed if isinstance(parsed, list) else [parsed]


def load_documents_from_snowflake(
    document_ids: list[str], document_slugs: list[str]
) -> dict:
    """
    Fetch English passages for the requested documents, grouped by document.

    Returns ``{document_id: {document_name, document_slug, ..., passages: [{text,
    text_block_id, passage_id, passage_idx, page_numbers}]}}``. Passages are in
    document reading order (``IDX``).
    """
    filters: list[str] = []
    params: list[str] = []
    if document_ids:
        placeholders = ", ".join(["%s"] * len(document_ids))
        filters.append(f"d.DOCUMENT_ID IN ({placeholders})")
        params.extend(document_ids)
    if document_slugs:
        placeholders = ", ".join(["%s"] * len(document_slugs))
        filters.append(f"d.DOCUMENT_SLUG IN ({placeholders})")
        params.extend(document_slugs)
    document_filter = " OR ".join(filters)

    query = f"""
    SELECT
        p.CONTENT AS text_block_text,
        p.ID AS passage_id,
        p.IDX AS passage_idx,
        p.PAGE_NUMBERS AS page_numbers,
        d.DOCUMENT_ID AS document_id,
        d.DOCUMENT_NAME AS document_name,
        d.DOCUMENT_SLUG AS document_slug,
        d.DOCUMENT_SOURCE_URL AS document_source_url,
        d.METADATA_FAMILY_IMPORT_ID AS family_import_id,
        d.METADATA_GEOGRAPHIES AS geographies
    FROM {DOCUMENTS_TABLE} d
    JOIN {PASSAGES_TABLE} p
        ON d.DOCUMENT_ID = p.DOCUMENT_ID
    WHERE p.LANGUAGE = 'en'
      AND p.CONTENT IS NOT NULL
      AND LENGTH(p.CONTENT) > {MINIMUM_TEXT_CHARS}
      AND ({document_filter})
    ORDER BY d.DOCUMENT_ID, p.IDX
    """

    console.print("❄️  Connecting to Snowflake")
    con = connect_to_snowflake(None, None, None)
    cur = con.cursor()
    cur.execute(query, params)
    df = cur.fetch_pandas_all()
    con.close()

    if df.empty:
        return {}

    # Snowflake folds unquoted identifiers to upper case
    df.columns = [c.lower() for c in df.columns]

    document_passage_dict: dict = {}
    for document_id, group in df.groupby("document_id", sort=False):
        passages = [
            {
                "text": row.text_block_text,
                "text_block_id": str(row.passage_idx),
                "passage_id": row.passage_id,
                "passage_idx": int(row.passage_idx),
                "page_numbers": [int(n) for n in _parse_array(row.page_numbers)],
            }
            for row in group.itertuples(index=False)
        ]
        first = group.iloc[0]
        document_passage_dict[document_id] = {
            "document_name": first["document_name"],
            "document_slug": first["document_slug"],
            "document_source_url": first["document_source_url"],
            "family_import_id": first["family_import_id"],
            "geographies": [str(g) for g in _parse_array(first["geographies"])],
            "passages": passages,
        }

    n_passages = sum(len(d["passages"]) for d in document_passage_dict.values())
    console.print(
        f"📝 Loaded {n_passages} passages from {len(document_passage_dict)} documents"
    )
    return document_passage_dict


def _get_pipeline_document(s3_client, document_id: str) -> Optional[bytes]:
    """Fetch a document's pipeline input, preferring its English translation."""
    for stem in (f"{document_id}_translated_en", document_id):
        try:
            response = s3_client.get_object(
                Bucket=PIPELINE_BUCKET, Key=f"{PIPELINE_PREFIX}/{stem}.json"
            )
            return response["Body"].read()
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") != "NoSuchKey":
                raise
    return None


def load_documents_from_pipeline(document_ids: list[str]) -> dict:
    """
    Read the passages that the inference pipeline would run on, grouped by document.

    Returns the same shape as ``load_documents_from_snowflake``. The pipeline's files
    have no document metadata, so the name, slug, URL, family and geographies are empty.
    """
    # flows.inference needs AWS_ENV to be set when it's imported
    os.environ.setdefault("AWS_ENV", AwsEnv.production.value)
    from flows.inference import document_passages, is_noop_document
    from flows.models import BaseParserOutputV2

    console.print(
        f"🪣 Reading documents from [bold white]s3://{PIPELINE_BUCKET}/{PIPELINE_PREFIX}[/]"
    )
    s3_client = get_s3_client(AwsEnv.production, aws_region)

    documents: dict = {}
    for document_id in document_ids:
        content = _get_pipeline_document(s3_client, document_id)
        if content is None:
            continue
        document = BaseParserOutputV2.model_validate_json(content)
        if is_noop_document(document):
            continue

        pages = (
            {
                block.id: [page.number for page in block.pages]
                for block in document.pdf_data.text_blocks
            }
            if document.pdf_data
            else {}
        )
        passages = [
            {
                "text": text,
                "text_block_id": str(idx),
                "passage_id": block_id,
                "passage_idx": idx,
                "page_numbers": pages.get(block_id, []),
            }
            for text, block_id, idx in document_passages(document)
        ]
        if passages:
            documents[document_id] = {
                "document_name": "",
                "document_slug": "",
                "document_source_url": "",
                "family_import_id": "",
                "geographies": [],
                "passages": passages,
            }

    n_passages = sum(len(d["passages"]) for d in documents.values())
    console.print(f"📝 Loaded {n_passages} passages from {len(documents)} documents")
    return documents


def _result_row(
    passage: dict, class_1_prob: float, threshold: float = THRESHOLD
) -> dict:
    """Build a result row, applying ``threshold`` to decide predicted_class."""
    class_0_prob = 1 - class_1_prob
    predicted_class = 1 if class_1_prob >= threshold else 0
    confidence = class_1_prob if predicted_class == 1 else class_0_prob
    return {
        "text": passage["text"],
        "text_block_id": passage["text_block_id"],
        "passage_id": passage["passage_id"],
        "passage_idx": passage["passage_idx"],
        "page_numbers": passage["page_numbers"],
        "predicted_class": predicted_class,
        "confidence": confidence,
        "class_0_prob": class_0_prob,
        "class_1_prob": class_1_prob,
    }


def predict_document(
    passages: list[dict],
    classifier: BertBasedClassifier,
    batch_size: int = BATCH_SIZE,
    progress: Optional[Progress] = None,
    task_id=None,
    threshold: float = THRESHOLD,
) -> tuple[list[dict], list[dict]]:
    """Classify all passages of a single document. Returns (results, errors)."""
    results: list[dict] = []
    errors: list[dict] = []

    for i in range(0, len(passages), batch_size):
        batch = passages[i : i + batch_size]
        texts = [p["text"] for p in batch]
        try:
            probabilities = classifier.predict_proba_batch(texts)
            for passage, probability in zip(batch, probabilities, strict=True):
                results.append(_result_row(passage, probability, threshold))
        except Exception as e:
            console.print(f"Error processing batch: [bold red]{e}[/]")
            # Retry one at a time, so one bad passage doesn't lose the whole batch
            for passage in batch:
                try:
                    [probability] = classifier.predict_proba_batch([passage["text"]])
                    results.append(_result_row(passage, probability, threshold))
                except Exception as single_e:
                    console.print(
                        f"Error processing single passage: [bold red]{single_e}[/]"
                    )
                    errors.append(
                        {
                            "text": passage["text"],
                            "text_block_id": passage["text_block_id"],
                        }
                    )

        if progress is not None and task_id is not None:
            progress.update(task_id, advance=len(batch))

    return results, errors


OUTPUT_COLUMNS = [
    "text",
    "text_block_id",
    "passage_id",
    "passage_idx",
    "page_numbers",
    "document_id",
    "document_name",
    "document_slug",
    "document_source_url",
    "family_import_id",
    "geographies",
    "predicted_class",
    "confidence",
    "class_0_prob",
    "class_1_prob",
]


def log_prediction_run(log_entries: list[dict], log_file_path: Path) -> None:
    """Append a one-row-per-document summary to a running log CSV."""
    if not log_entries:
        return
    new_df = pd.DataFrame(log_entries)
    if log_file_path.exists():
        try:
            existing = pd.read_csv(log_file_path)
            new_df = pd.concat([existing, new_df], ignore_index=True)
        except Exception as e:
            console.print(f"⚠️ Could not read existing log ({e}); overwriting")
    new_df.to_csv(log_file_path, index=False)
    console.print(f"📝 Logged run to [bold green]{log_file_path}[/]")


@app.command()
def main(
    document_id: Optional[list[str]] = typer.Option(
        None, "--document-id", help="Document id to classify (repeatable)."
    ),
    document_slug: Optional[list[str]] = typer.Option(
        None, "--document-slug", help="Document slug to classify (repeatable)."
    ),
    ids_file: Optional[Path] = typer.Option(
        None,
        "--ids-file",
        help="File with one document id per line (# comments allowed).",
        exists=True,
        dir_okay=False,
    ),
    source: Source = typer.Option(
        Source.snowflake,
        help=(
            "Where to read passages from: Snowflake, or the S3 files that the "
            "inference pipeline runs on (document ids only, no document metadata)."
        ),
    ),
    combined_output: Optional[Path] = typer.Option(
        None,
        "--combined-output",
        help=(
            "Also write all predictions to this single file (.parquet or .csv), "
            "alongside the per-document CSVs."
        ),
    ),
    threshold: float = typer.Option(
        THRESHOLD, help="class_1_prob threshold for predicted_class."
    ),
    batch_size: int = typer.Option(BATCH_SIZE, help="Inference batch size."),
    classifier_wandb_path: str = typer.Option(
        CLASSIFIER_WANDB_PATH, help="W&B path of the BertBasedClassifier to run."
    ),
):
    """Classify the passages of the requested documents and save per-document CSVs."""
    document_ids = list(document_id or [])
    if ids_file is not None:
        document_ids += read_ids_file(ids_file)
    document_ids = list(dict.fromkeys(document_ids))
    document_slugs = document_slug or []
    if not document_ids and not document_slugs:
        console.print(
            "[bold red]Provide at least one --document-id, --document-slug or "
            "--ids-file[/]"
        )
        raise typer.Exit(code=1)
    if source is Source.pipeline and document_slugs:
        console.print("[bold red]--document-slug only works with --source snowflake[/]")
        raise typer.Exit(code=1)
    if combined_output is not None and combined_output.suffix not in (
        ".parquet",
        ".csv",
    ):
        console.print("[bold red]--combined-output must end in .parquet or .csv[/]")
        raise typer.Exit(code=1)

    classifier = load_classifier(classifier_wandb_path)

    if source is Source.pipeline:
        documents = load_documents_from_pipeline(document_ids)
    else:
        documents = load_documents_from_snowflake(document_ids, document_slugs)
    if not documents:
        console.print("[bold yellow]No passages found for the requested documents[/]")
        raise typer.Exit()

    output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    current_date = date.today().strftime("%Y-%m-%d")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    all_results: list[dict] = []
    log_entries: list[dict] = []
    total_passages = sum(len(d["passages"]) for d in documents.values())

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        MofNCompleteColumn(),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Labeling passages", total=total_passages)

        for doc_id, doc in documents.items():
            rows, errors = predict_document(
                doc["passages"],
                classifier,
                batch_size,
                progress=progress,
                task_id=task,
                threshold=threshold,
            )

            for r in rows:
                r["document_id"] = doc_id
                for key in (
                    "document_name",
                    "document_slug",
                    "document_source_url",
                    "family_import_id",
                    "geographies",
                ):
                    r[key] = doc[key]

            # Write each document's results immediately so an interrupted run
            # keeps everything completed so far.
            slug = doc["document_slug"] or doc_id
            if rows:
                out_path = output_dir / f"{slug}.csv"
                pd.DataFrame(rows, columns=OUTPUT_COLUMNS).to_csv(out_path, index=False)
                console.print(f"✅ Saved {len(rows)} predictions to {out_path}")
            if errors:
                err_path = output_dir / f"{slug}__errors.csv"
                pd.DataFrame(errors).to_csv(err_path, index=False)

            class_1 = sum(1 for r in rows if r["predicted_class"] == 1)
            log_entries.append(
                {
                    "timestamp": timestamp,
                    "date": current_date,
                    "document_id": doc_id,
                    "document_name": doc["document_name"],
                    "model_name": classifier_wandb_path,
                    "total_passages": len(rows),
                    "policy_mentions_detected": class_1,
                    "no_policy_mentions": len(rows) - class_1,
                    "errors": len(errors),
                }
            )
            all_results.extend(rows)

    _print_summary(all_results)
    log_prediction_run(log_entries, output_dir.parent / "runs_log.csv")

    if combined_output is not None:
        combined_output.parent.mkdir(parents=True, exist_ok=True)
        combined = pd.DataFrame(all_results, columns=OUTPUT_COLUMNS)
        combined["threshold"] = threshold
        if combined_output.suffix == ".parquet":
            combined.to_parquet(combined_output, index=False)
        else:
            combined.to_csv(combined_output, index=False)
        console.print(
            f"✅ Saved {len(combined)} predictions to [bold green]{combined_output}[/]"
        )

    _report_coverage(document_ids, documents, log_entries)


def _report_coverage(
    requested_ids: list[str], documents: dict, log_entries: list[dict]
) -> None:
    """Flag requested documents that returned no passages or no positives."""
    missing = [d for d in requested_ids if d not in documents]
    no_positives = [
        e["document_id"] for e in log_entries if e["policy_mentions_detected"] == 0
    ]
    console.print(
        f"\n📋 Requested {len(requested_ids)} ids, got passages for "
        f"{sum(1 for d in requested_ids if d in documents)}"
    )
    for d in missing:
        console.print(f"  [bold red]⚠️ no passages[/]: {d}")
    for d in no_positives:
        console.print(f"  [bold yellow]⚠️ zero positives[/]: {d}")


def _print_summary(results: list[dict]) -> None:
    """Print a rich table + class interpretation across all documents."""
    table = Table(
        title="🎯 Model Predictions",
        show_header=True,
        header_style="bold blue",
        show_lines=True,
    )
    table.add_column("Text", style="white", max_width=60)
    table.add_column("Document", style="white", max_width=40)
    table.add_column("Class", style="cyan", justify="center")
    table.add_column("Confidence", style="green", justify="right")

    for r in results[:50]:
        display_text = r["text"][:80] + "..." if len(r["text"]) > 80 else r["text"]
        class_color = "green" if r["predicted_class"] == 1 else "red"
        table.add_row(
            display_text,
            r["document_name"],
            f"[{class_color}]{r['predicted_class']}[/]",
            f"{r['confidence']:.3f}",
        )
    console.print(table)
    if len(results) > 50:
        console.print(f"(showing first 50 of {len(results)} passages)")

    class_1 = sum(1 for r in results if r["predicted_class"] == 1)
    avg_conf = float(np.mean([r["confidence"] for r in results])) if results else 0.0
    console.print("\n📊 Summary:")
    console.print(f"  Total predictions: {len(results)}")
    console.print(f"  Class 0 (no mention): {len(results) - class_1}")
    console.print(f"  Class 1 (mention):    {class_1}")
    console.print(f"  Average confidence:   {avg_conf:.3f}")
    console.print(
        "\n💡 Class 0 = [red]no policy mention[/], Class 1 = [green]policy mention[/]"
    )


if __name__ == "__main__":
    app()
