import json
import tomllib
import asyncio

from dataclasses import dataclass
from typing import Any
from opentelemetry import trace
from contextlib import contextmanager
from datetime import datetime

from snowflake import snowpark as sp
from snowflake.cortex._complete import ResponseFormat
from snowflake.cortex import CompleteOptions, complete

from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext, IsInstance
from pydantic_evals.evaluators.common import IsInstance

from trulens.core.otel.instrument import instrument
from trulens.otel.semconv.trace import BASE_SCOPE, SpanAttributes
from trulens.apps.app import TruApp
from trulens.connectors.snowflake import SnowflakeConnector

import example
import pydantic_helpers

# pydantic-eval part

dataset: Dataset = Dataset(
    cases=[
        Case(name=input.id, inputs=input, expected_output=output)
        for input, output in example.dataset
    ]
)


@dataclass
class MyEvaluator(Evaluator):
    async def evaluate(
        self, ctx: EvaluatorContext[example.Output, example.Output]
    ) -> float:
        if expected_output := ctx.expected_output:
            return float(ctx.output.sentiment == expected_output.sentiment)
        return 0.0


dataset.add_evaluator(MyEvaluator())


@instrument()
async def call_llm(prompt: str, model: str, options: CompleteOptions) -> str:
    return str(
        await asyncio.to_thread(
            complete,
            prompt=prompt,
            model=model,
            options=options,
            session=session,
        )
    )


async def predict(input: example.Input) -> example.Output:
    prompt_template = "Which is the sentiment of the following text and give a reason for your classification: \n{some_text}"
    prompt: str = prompt_template.format(**input.model_dump())
    schema: dict = example.Output.model_json_schema()
    response_format = ResponseFormat(
        type="json",
        schema=schema,
    )
    options = CompleteOptions(
        temperature=0.0,
        max_tokens=20_000,
        response_format=response_format,
    )
    model: str = "claude-4-sonnet"

    response: str = await call_llm(prompt, model, options)
    result: example.Output = example.Output.model_validate_json(response)
    return result


# TruLens part


with open("config.toml", "rb") as f:
    credentials: dict[str, Any] = tomllib.load(f)["connections"]["trulens"]
session: sp.Session = sp.Session.builder.configs(credentials).create()

report = pydantic_helpers.trulens_run(
    app_name="test",
    app_version="v2",
    dataset_name="sentiment_data",
    session=session,
    dataset=dataset,
    task=predict,
)

report.print(include_input=True, include_output=True, include_durations=False)
