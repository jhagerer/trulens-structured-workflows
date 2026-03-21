from trulens.core import TruSession
from trulens.dashboard import run_dashboard
from helpers import get_snowflake_engine
from typing import Any
from example import dataset
import polars as pl


# run dashboard locally with Snowflake backend
engine = get_snowflake_engine()
session: TruSession = TruSession(database_engine=engine)

df: pl.DataFrame = pl.from_dicts(
    [
        dict(
            query_id=getattr(x[0], "id"),
            query=x[0].model_dump_json(),
            expected_response=x[1].model_dump_json(),
        )
        for x in dataset
    ]
)

session.add_ground_truth_to_dataset(
    dataset_name="test_dataset_new",
    ground_truth_df=df.to_pandas(),
    dataset_metadata={"domain": "Random QA"},
)
