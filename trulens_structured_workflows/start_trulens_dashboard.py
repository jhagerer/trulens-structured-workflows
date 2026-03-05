from trulens.core import TruSession
from trulens.dashboard import run_dashboard
from helpers import get_snowflake_engine
from typing import Any

# run dashboard locally with Snowflake backend
engine = get_snowflake_engine()
session = TruSession(database_engine=engine)
run_dashboard(session)

# TODO: use the following for deploying to snowpark container services
# run_dashboard(session, spcs_mode=True)
