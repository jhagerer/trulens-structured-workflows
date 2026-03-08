"""Prompt engineering experiment tracking using Snowflake ML APIs."""

from PIL.ExifTags import Base

import hashlib
import os
import time
import types
import pandas as pd
import polars as pl
import toml

from abc import ABC
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Generic, TypeVar
from tqdm.auto import tqdm
from opentelemetry import trace
from pydantic import BaseModel, Field

from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import serialization

from snowflake.cortex import CompleteOptions, complete
from snowflake.cortex._complete import ResponseFormat
from snowflake.sqlalchemy import URL
from snowflake.snowpark import Session

from sqlalchemy import create_engine
from sqlalchemy.engine.base import Engine

from trulens.apps.app import TruApp
from trulens.connectors.snowflake import SnowflakeConnector
from trulens.core.database.connector.base import DBConnector
from trulens.core.feedback import Provider
from trulens.core.metric import Metric, Selector
from trulens.core.otel.instrument import instrument
from trulens.core.run import Run, RunStatus
from trulens.otel.semconv.trace import SpanAttributes

t0 = time.time()

InputType = TypeVar("InputType", bound=BaseModel)
OutputType = TypeVar("OutputType", bound=BaseModel)


class ExperimentDefinition(BaseModel, ABC, Generic[InputType, OutputType]):
    """Base class for an experiment with a prompt or an LLM workflow.

    If `workflow_function` is defined, this will run the thereby defined LLM workflow.
    If `prompt_template_str` is defined, this will run the prompt.
    """

    model_config = {"arbitrary_types_allowed": True}

    dataset_name: str
    prompt_template_str: str | None = ""
    model_version: str
    input_model: type[InputType]
    response_model: type[OutputType]
    llm_model: str = "claude-4-sonnet"
    temperature: float = 0.0
    max_tokens: int = 20_000
    dataset: list[tuple[InputType, OutputType | None]] = []
    output_dataset: list[OutputType] = []
    dataset_version: str
    run_id: str = Field(
        default_factory=lambda: datetime.now().strftime("%y-%m-%d-%H-%M-%S")
    )
    workflow_function: Callable[[InputType], OutputType] | None = None
    metrics: list[Callable[[Any, str, str], float]] = []
    session: Session | None = None

    @instrument()
    def apply(self, input_data: InputType) -> OutputType:
        """Method to run the worklow_function or the prompt (when defined)."""
        if self.workflow_function:
            return self.workflow_function(input_data)

        if prompt_template := self.prompt_template_str:
            prompt: str = prompt_template.format(**input_data.model_dump())
            schema: dict = self.response_model.model_json_schema()
            response_format = ResponseFormat(
                type="json",
                schema=schema,
            )
            options = CompleteOptions(
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format=response_format,
            )
            model: str = self.llm_model

            response: str = str(
                complete(
                    prompt=prompt,
                    model=model,
                    options=options,
                    session=self.session,
                )
            )
            result: OutputType = self.response_model.model_validate_json(
                response
            )
            return result
        raise Exception("No prompt template and no workflow function given.")

    @property
    def run_name(self) -> str:
        return f"data_{self.dataset_version}_prompt_{self.model_version}_run_{self.run_id}"


class ExperimentRun:
    """An ExperimentRun starts the experiment and manages its state."""

    def __init__(
        self,
        conn: DBConnector,
        exp: ExperimentDefinition,
    ):
        self.results: list[BaseModel] = []
        self.exp_def: ExperimentDefinition = exp

        # Initialize TruLens evaluation
        self.tru_connector: DBConnector = conn

        self.eval_metrics: list[Metric] = []
        prov = Provider()
        for fun in self.exp_def.metrics:
            object.__setattr__(
                prov, self.fn.__name__, types.MethodType(fun, prov)
            )
            metric_fn = getattr(prov, self.fn.__name__)
            metric = Metric(
                implementation=metric_fn,
                selectors={
                    "output": Selector.select_record_output(),
                    "ground_truth": Selector(
                        span_type=SpanAttributes.SpanType.RECORD_ROOT,
                        span_attribute=SpanAttributes.RECORD_ROOT.GROUND_TRUTH_OUTPUT,
                    ),
                },
            )
            self.eval_metrics.append(metric)

        if isinstance(conn, SnowflakeConnector):
            self.tru_app = TruApp(
                app=self,
                app_name=exp.dataset_name + "_truapp",
                app_version=exp.dataset_version,
                connector=self.tru_connector,
                main_method=self._evaluate_sample,
                metadata=dict(
                    model_version=exp.model_version,
                    dataset_version=exp.dataset_version,
                    dataset_name=exp.dataset_name,
                    username=os.getlogin(),
                ),
            )
        else:
            self.tru_app = TruApp(
                app=self,
                app_name=f"{exp.dataset_name}",
                app_version=f"{exp.run_id}",
                connector=self.tru_connector,
                main_method=self._evaluate_sample,
                metadata=dict(
                    model_version=exp.model_version,
                    dataset_version=exp.dataset_version,
                    dataset_name=exp.dataset_name,
                    username=os.getlogin(),
                ),
            )
            if self.exp_def.dataset:
                self._save_dataset()
            else:
                dataset = self._load_dataset()
                object.__setattr__(self.exp_def, "dataset", dataset)

    def start(self) -> None:
        """Starts the TruLens evaluation run and collects all metrics eventually."""
        if not isinstance(self.tru_connector, SnowflakeConnector):
            with self.tru_app, ThreadPoolExecutor(16) as e:
                data: list[tuple] = self.exp_def.dataset
                inputs: list[BaseModel] = [x[0] for x in data]
                targets: list[BaseModel | None] = [x[1] for x in data]
                n: int = len(inputs)
                desc: str = "Executing LLM workflows in parallel..."
                results: list[str] = list(
                    tqdm(e.map(self.fn, inputs, targets), total=n, desc=desc)
                )
                parse = self.exp_def.response_model.model_validate_json
                results_parsed: list[BaseModel] = [parse(x) for x in results]
                self.results.extend(results_parsed)

            trace.get_tracer_provider().force_flush(timeout_millis=120000)
            events: pd.DataFrame = self.tru_app.session.get_events(
                app_name=self.tru_app.app_name,
                app_version=self.tru_app.app_version,
            )
            time.sleep(2)
            self.tru_app.session.compute_feedbacks_on_events(
                events=events, feedbacks=self.eval_metrics
            )

        else:
            with self.tru_app.live_run(
                run_name=self.exp_def.run_name,
                dataset_name=f"{self.exp_def.dataset_name}_{self.exp_def.dataset_version}",
                description=self.exp_def.prompt_template_str,
                label=os.getlogin(),
            ) as live_run:
                with ThreadPoolExecutor(16) as e:
                    data = self.exp_def.dataset
                    inputs = [x[0] for x in data]
                    targets = [x[1] for x in data]
                    n = len(inputs)
                    desc = "Executing LLM workflows in parallel..."
                    results = list(
                        tqdm(
                            e.map(self.fn, inputs, targets), total=n, desc=desc
                        )
                    )
                    parse = self.exp_def.response_model.model_validate_json
                    results_parsed = [parse(x) for x in results]
                    self.results.extend(results_parsed)

                print("Counting inputs to be ingested...")
                for _ in range(n):
                    live_run.count_input()

                run: Run = live_run.run

            if self.exp_def.metrics:
                with tqdm(
                    desc="Waiting for trace ingest to finish...",
                    unit="s",
                    bar_format="{desc}: {elapsed} elapsed [{n} checks]",
                ) as pbar:
                    while run.get_status() != RunStatus.INVOCATION_COMPLETED:
                        time.sleep(1)
                        pbar.update(1)

                print("Compute evaluation metrics...")
                run.compute_metrics(metrics=self.eval_metrics)

        print("Flushing...")
        trace.get_tracer_provider().force_flush(timeout_millis=120000)

    def fn(self, in_model: BaseModel, output_model: BaseModel | None) -> str:
        input: str = in_model.model_dump_json(indent=2)
        ground_truth: str = (
            output_model.model_dump_json(indent=2) if output_model else ""
        )
        try:
            id = in_model.id
        except Exception:
            id = hashlib.md5(str(input).encode()).hexdigest()[:12]
        with self.tru_app.input(id):
            result_str: str = self._evaluate_sample(input, ground_truth)
        return result_str

    @instrument(
        attributes={
            SpanAttributes.RECORD_ROOT.INPUT: "input",
            SpanAttributes.RECORD_ROOT.GROUND_TRUTH_OUTPUT: "ground_truth",
            SpanAttributes.RECORD_ROOT.OUTPUT: "return",
        },
    )
    def _evaluate_sample(self, input: str, ground_truth: str) -> str:
        """Evaluate a single sample."""
        InputModel: type[BaseModel] = self.exp_def.input_model
        input_data: BaseModel = InputModel.model_validate_json(input)
        result: BaseModel = self.exp_def.apply(input_data)
        return result.model_dump_json(indent=2)

    def _save_dataset(self) -> None:
        """Save ExperimentDefinition.dataset to TruLens ground truth tables."""
        if not self.exp_def.dataset:
            return

        dataset_key = (
            f"{self.exp_def.dataset_name}_{self.exp_def.dataset_version}"
        )
        print(f"Saving dataset {dataset_key}...")
        rows: list[dict[str, Any]] = []
        for inp, gt in self.exp_def.dataset:
            try:
                query_id = str(inp.id)
            except AttributeError:
                inp_buf: bytes = inp.model_dump_json().encode()
                query_id: str = hashlib.md5(string=inp_str).hexdigest()[:12]

            rows.append(
                {
                    "query": inp.model_dump_json(),
                    "query_id": query_id,
                    "expected_response": gt.model_dump_json() if gt else "",
                }
            )

        df: pl.DataFrame = pl.from_dicts(rows)
        self.tru_app.session.add_ground_truth_to_dataset(
            dataset_name=dataset_key,
            ground_truth_df=df.to_pandas(),
            dataset_metadata={
                "dataset_name": self.exp_def.dataset_name,
                "dataset_version": self.exp_def.dataset_version,
                "input_model": self.exp_def.input_model.__name__,
                "response_model": self.exp_def.response_model.__name__,
            },
        )

    def _load_dataset(self) -> list[tuple[BaseModel, BaseModel | None]]:
        """Load dataset from TruLens ground truth tables by dataset_name and dataset_version."""
        dataset_key = (
            f"{self.exp_def.dataset_name}_{self.exp_def.dataset_version}"
        )
        print(f"Loading dataset {dataset_key}...")
        pandas_df: pd.DataFrame = self.tru_app.session.get_ground_truth(
            dataset_name=dataset_key
        )
        df: pl.DataFrame = pl.from_pandas(pandas_df)

        if len(df) == 0:
            raise ValueError(
                f"No dataset found for '{dataset_key}'. "
                f"Provide data in ExperimentDefinition.dataset or save it first."
            )

        InputModel = self.exp_def.input_model
        OutputModel = self.exp_def.response_model
        dataset: list[tuple[BaseModel, BaseModel | None]] = []

        for row in df.iter_rows(named=True):
            inp: BaseModel = InputModel.model_validate_json(row["query"])
            gt: BaseModel | None = None
            if resp := row.get("expected_response"):
                gt: BaseModel = OutputModel.model_validate_json(resp)
            dataset.append((inp, gt))

        return dataset


def get_snowflake_engine() -> Engine:
    with open("config.toml") as f:
        config: dict[str, Any] = toml.load(f)["connections"]["trulens"]

    with open(config["private_key_file"]) as f:
        key: str = f.read()

    p_key = serialization.load_pem_private_key(
        key.encode(), password=None, backend=default_backend()
    )

    pkb: bytes = p_key.private_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )

    engine: Engine = create_engine(
        URL(**config),
        connect_args={"private_key": pkb},
    )
    return engine
