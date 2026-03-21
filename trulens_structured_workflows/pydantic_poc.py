import tomllib
from dataclasses import dataclass
from snowflake import snowpark as sp
from typing import Any
from opentelemetry import trace
from contextlib import contextmanager
from datetime import datetime

from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext, IsInstance
from pydantic_evals.evaluators.common import IsInstance

from trulens.core.otel.instrument import instrument
from trulens.apps.app import TruApp
from trulens.connectors.snowflake import SnowflakeConnector

import pydantic_helpers

# pydantic-eval part

case1 = Case(
    name="simple_case",
    inputs="What is the capital of France?",
    expected_output="Paris",
    metadata={"difficulty": "easy"},
)

dataset = Dataset(cases=[case1])
dataset.add_evaluator(IsInstance(type_name="str"))


@dataclass
class MyEvaluator(Evaluator):
    async def evaluate(self, ctx: EvaluatorContext[str, str]) -> float:
        if ctx.output == ctx.expected_output:
            return 1.0
        if (output := ctx.output) and (expected_output := ctx.expected_output):
            if (
                isinstance(output, str)
                and expected_output.lower() in output.lower()
            ):
                return 0.8
            else:
                return 0.0
        return 0.0


dataset.add_evaluator(MyEvaluator())


@instrument()
async def guess_city(question: str) -> str:
    return "Paris"


# TruLens part


with open("config.toml", "rb") as f:
    credentials: dict[str, Any] = tomllib.load(f)["connections"]["trulens"]
session: sp.Session = sp.Session.builder.configs(credentials).create()

report = pydantic_helpers.trulens_run(
    app_name="test",
    app_version="v1",
    dataset_name="test_data",
    session=session,
    dataset=dataset,
    task=guess_city,
)

report.print(include_input=True, include_output=True, include_durations=False)
