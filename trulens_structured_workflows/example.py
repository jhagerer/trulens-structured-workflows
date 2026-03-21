"""Example: Classifying random texts with regards to sentiment."""

# %%
import os
import helpers
import tomllib

from pydantic import BaseModel
from typing import Literal, Any
from snowflake.snowpark import Session

from trulens.core.feedback import Provider
from trulens.core.database.connector.default import DefaultDBConnector

print("Creating a new session...")

# This uses standard snowflake tables which is compatible to the standard TruLens dashboard
# tru_connector = DefaultDBConnector(
#     database_engine=helpers.get_snowflake_engine()
# )

# A Snowpark Session object is necessary since we use Cortex Complete
with open("config.toml", "rb") as f:
    credentials: dict[str, Any] = tomllib.load(f)["connections"]["trulens"]
session: Session = Session.builder.configs(credentials).create()

# Use the following for using event tables and Snowflake Evaluations dashboard
from trulens.connectors.snowflake import SnowflakeConnector

tru_connector = SnowflakeConnector(snowpark_session=session)

# %%

print("Creating a new experiment definition...")


class Input(BaseModel):
    id: str
    some_text: str


class Output(BaseModel):
    sentiment: Literal["positive", "negative"]
    reason: str


def sentiment_classification(
    self: Provider, output: str, ground_truth: str
) -> float:
    """This defines the metric for TruLens evaluation."""
    parsed_output: Output = Output.model_validate_json(output)
    parsed_ground_truth: Output = Output.model_validate_json(ground_truth)
    equal: bool = parsed_output.sentiment == parsed_ground_truth.sentiment
    return float(int(equal))


dataset: list[tuple[Input, Output]] = [
    (
        Input(id="happy_day", some_text="What a happy day!"),
        Output(sentiment="positive", reason=""),
    ),
    (
        Input(id="sad_day", some_text="What a sad day!"),
        Output(sentiment="negative", reason=""),
    ),
    (
        Input(
            id="good_day", some_text="I am looking forward to step out today."
        ),
        Output(sentiment="positive", reason=""),
    ),
]


def main() -> None:

    exp_def: helpers.ExperimentDefinition = helpers.ExperimentDefinition(
        dataset_name="sentiment_analysis",
        prompt_template_str="Which is the sentiment of the following text and give a reason for your classification: \n{some_text}",
        model_version="v1",
        input_model=Input,
        response_model=Output,
        dataset=dataset,
        dataset_version="v1",
        llm_model="llama3.1-8b",
        metrics=[sentiment_classification],
        session=session,
    )

    print("Run evaluation...")

    exp_run = helpers.ExperimentRun(conn=tru_connector, exp=exp_def)

    exp_run.start()


# %%

if __name__ == "__main__":
    main()
