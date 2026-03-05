# Description

This is a small Python module enabling you to use [TruLens](https://www.trulens.org/) for prompt engineering and LLM workflow development much easier.

In particular, you will achieve the following:

- performing quick iteration for prompt engineering and LLM workflow development
- using Pydantic for structured inputs and outputs
- using TruLens to save traces and evaluation results
- visualize traces and evaluation results in TruLens dashboard

By default, Snowflake standard tables is configured as the backend. However, you can easily switch to other database backend, such as SQlite. Moreover, you can use Snowflake Event Tables too, such that your traces and metrics will be visible in the Snowflake native Evaluations dashboard.

When you perform prompt engineering, Snowflake Cortex is used as default LLM provider. For LLM workflow development, you may instrument your LLM and tool calls with any OpenTelemetry compatible framework, which TruLens will show in the dashboard eventually.


# Setup

Prerequisites: Have uv and Python 3.12 installed.

1. `uv sync --group dev`
2. `cp config.toml.template config.toml` -> edit accordingly


# Run

```
uv run python trulens_structured_workflows/example.py
```

# Example Usage

```python
import trulens_structured_workflows.helpers
from pydantic import BaseModel
from trulens.core.feedback import Provider

# Create an experiment definition with input and output format and a metric

class Input(BaseModel):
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


exp_def: helpers.ExperimentDefinition = helpers.ExperimentDefinition(
    dataset_name="sentiment_analysis",
    prompt_template_str="Which is the sentiment of the following text and give a reason for your classification: \n{some_text}",
    model_version="v15",
    input_model=Input,
    response_model=Output,
    dataset=[
        (
            Input(some_text="What a happy day!"),
            Output(sentiment="positive", reason=""),
        ),
        (
            Input(some_text="What a sad day!"),
            Output(sentiment="negative", reason=""),
        ),
        (
            Input(some_text="I am looking forward to step out today."),
            Output(sentiment="positive", reason=""),
        ),
    ],
    dataset_version="v13",
    llm_model="llama3.1-8b",
    metrics=[sentiment_classification],
    session=session,  # Snowpark session for using Cortex LLMs
)

# Run the evaluation

exp_run = helpers.ExperimentRun(tru_connector=tru_connector, exp_def=exp_def)
exp_run.start()
```

# Open Dashboard for Traces and Metrics Inspection

```
uv run python trulens_structured_workflows/start_trulens_dashboard.py
```

Note that the dashboard must be run from a separate thread.

# Change Database Backend

Under `trulens_structured_workflows.helpers.get_snowflake_engine`, you just may change the engine instance at the end of the function.