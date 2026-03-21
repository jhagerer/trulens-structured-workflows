# pydantic_helpers.py
import io
import os
import dataclasses
import json

from collections.abc import Callable, Awaitable
from typing import Any, TypeVar
from snowflake import snowpark as sp
from opentelemetry import trace
from datetime import datetime

from pydantic import BaseModel
from pydantic_evals import Dataset
from pydantic_evals.reporting import EvaluationReportAdapter

from trulens.apps.app import TruApp
from trulens.connectors.snowflake import SnowflakeConnector
from trulens.core.otel.instrument import instrument
from trulens.otel.semconv.trace import BASE_SCOPE, SpanAttributes


def _ensure_stage(session: sp.Session, stage_name: str):
    session.sql(
        f"CREATE STAGE IF NOT EXISTS {stage_name} DIRECTORY = (ENABLE = TRUE)"
    ).collect()


def _upload_json(
    session: sp.Session, stage_name: str, filename: str, json_str: str
):
    stream = io.BytesIO(json_str.encode("utf-8"))
    session.file.put_stream(
        stream, f"@{stage_name}/{filename}", auto_compress=False, overwrite=True
    )


InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)


def trulens_run(
    app_name: str,
    app_version: str,
    dataset_name: str,
    session: sp.Session,
    dataset: Dataset,
    task: Callable[[InputT], OutputT | Awaitable[OutputT]],
):
    """Run pydantic-evals dataset evaluation with TruLens tracking."""
    run_name: str = datetime.now().strftime("%Y-%m-%d-%H:%M:%S")
    username: str = os.getlogin()

    task_decorated = instrument(
        # span_type=SpanAttributes.SpanType.RECORD_ROOT,
        span_type="workflow",  # ty:ignore[invalid-argument-type]
        # Keep custom attributes focused on output COVERAGE_* keys.
        attributes=lambda ret, exception, *args, **kwargs: (
            {
                SpanAttributes.RECORD_ROOT.INPUT: args[0].model_dump_json(
                    indent=2
                ),
                SpanAttributes.RECORD_ROOT.OUTPUT: ret.model_dump_json(
                    indent=2
                ),
            }
            | {
                f"{BASE_SCOPE}.input.{x}": str(
                    getattr(args[0], x) if ret else ""
                )
                for x in args[0].__fields__
            }
            | {
                f"{BASE_SCOPE}.output.{x}": str(getattr(ret, x) if ret else "")
                for x in ret.__fields__
            }
            | {
                "ai.observability.metadata.app_name": app_name,
                "ai.observability.metadata.app_version": app_version,
                "ai.observability.metadata.run_name": run_name,
                "ai.observability.metadata.username": username,
            }
        ),
    )(task)

    _ensure_stage(session, "pydantic_datasets")
    _ensure_stage(session, "pydantic_reports")

    # Upload dataset
    dataset_json = dataset.model_dump_json(indent=2)
    _upload_json(
        session,
        "pydantic_datasets",
        f"{app_name}__{app_version}__{run_name}.json",
        dataset_json,
    )

    connector = SnowflakeConnector(snowpark_session=session)
    tru_app = TruApp(
        app=None,
        app_name=app_name,
        app_version=app_version,
        connector=connector,
    )

    metadata = {
        "app_name": app_name,
        "app_version": app_version,
        "run_name": run_name,
        "username": username,
    }

    with tru_app.live_run(
        run_name=run_name, dataset_name=dataset_name
    ) as live_run:
        report = dataset.evaluate_sync(task_decorated, metadata=metadata)
        for _ in range(len(dataset.cases)):
            live_run.count_input()

    trace.get_tracer_provider().force_flush(timeout_millis=120_000)

    # Upload report
    report_dict: dict = EvaluationReportAdapter.dump_python(report)
    report_json = EvaluationReportAdapter.dump_json(report, indent=2).decode(
        "utf-8"
    )

    _upload_json(
        session,
        "pydantic_reports",
        f"{username}__{app_name}__{app_version}__{run_name}.json",
        report_json,
    )

    return report
