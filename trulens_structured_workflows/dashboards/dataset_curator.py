import streamlit as st
import json
import hashlib
import pandas as pd
import tomllib

from typing import Any

from snowflake.snowpark.context import get_active_session
from snowflake.snowpark import Session

from trulens.core import TruSession
from trulens.core.database.connector.default import DefaultDBConnector
from trulens.connectors.snowflake import SnowflakeConnector


def get_session() -> Session:
    try:
        from snowflake.snowpark.context import get_active_session

        session = get_active_session()
        return session
    except Exception:
        with open("config.toml", "rb") as f:
            cred: dict[str, Any] = tomllib.load(f)["connections"]["trulens"]
        session = Session.builder.configs(cred).create()
        return session


session: Session = get_session()

# ── TruLens-compatible hashing ───────────────────────────────


def _dataset_id(name: str, meta: dict) -> str:
    """Replicate TruLens dataset ID hashing."""
    content: str = json.dumps({"name": name, "meta": meta}, sort_keys=True)
    h: str = hashlib.md5(content.encode()).hexdigest()
    return f"dataset_hash_{h}"


def _ground_truth_id(
    query: str, query_id: str, expected_response: str, dataset_id: str
) -> str:
    """Replicate TruLens ground truth ID hashing."""
    content: str = json.dumps(
        {
            "query": query,
            "query_id": query_id,
            "expected_response": expected_response,
            "dataset_id": dataset_id,
        },
        sort_keys=True,
    )
    h: str = hashlib.md5(content.encode()).hexdigest()
    return f"ground_truth_hash_{h}"


# ── Helpers ──────────────────────────────────────────────────


def list_datasets() -> list[dict]:
    rows = session.sql("""
        SELECT d.DATASET_ID, d.DATASET_JSON, COUNT(g.GROUND_TRUTH_ID) AS sample_count
        FROM TRULENS_DATASET d
        LEFT JOIN TRULENS_GROUND_TRUTH g ON d.DATASET_ID = g.DATASET_ID
        GROUP BY d.DATASET_ID, d.DATASET_JSON
        ORDER BY d.DATASET_ID
    """).collect()
    results: list[dict[str, Any]] = []
    for row in rows:
        meta = json.loads(row["DATASET_JSON"])
        results.append(
            {
                "dataset_id": row["DATASET_ID"],
                "name": meta.get("name", row["DATASET_ID"]),
                "meta": meta.get("meta", {}),
                "sample_count": row["SAMPLE_COUNT"],
            }
        )
    return results


def load_samples(dataset_id: str) -> pd.DataFrame:
    rows = session.sql(f"""
        SELECT GROUND_TRUTH_ID, GROUND_TRUTH_JSON
        FROM TRULENS_GROUND_TRUTH
        WHERE DATASET_ID = '{dataset_id}'
    """).collect()
    if not rows:
        return pd.DataFrame(
            columns=[
                "ground_truth_id",
                "query_id",
                "query",
                "expected_response",
            ]
        )
    samples: list[dict[str, Any]] = []
    for row in rows:
        gt = json.loads(row["GROUND_TRUTH_JSON"])
        samples.append(
            {
                "ground_truth_id": gt.get("ground_truth_id", ""),
                "query_id": gt.get("query_id", ""),
                "query": gt.get("query", ""),
                "expected_response": gt.get("expected_response", ""),
            }
        )
    return pd.DataFrame(samples)


def ensure_dataset(name: str, meta: dict | None = None) -> str:
    """Create dataset row if it doesn't exist. Returns dataset_id."""
    meta = meta or {}
    ds_id: str = _dataset_id(name, meta)
    dataset_json = json.dumps(
        {
            "dataset_id": ds_id,
            "name": name,
            "meta": meta,
        }
    )
    session.sql(f"""
        MERGE INTO TRULENS_DATASET t
        USING (SELECT '{ds_id}' AS DATASET_ID) s
        ON t.DATASET_ID = s.DATASET_ID
        WHEN NOT MATCHED THEN INSERT (DATASET_ID, DATASET_JSON)
            VALUES ('{ds_id}', $${dataset_json}$$)
    """).collect()
    return ds_id


def add_sample(
    dataset_name: str, dataset_meta: dict, input_json: str, gt_json: str | None
):
    """Add a single sample directly to TRULENS_GROUND_TRUTH."""
    ds_id: str = ensure_dataset(dataset_name, dataset_meta)

    # Try to extract id from input JSON, fallback to hash
    try:
        parsed_input = json.loads(input_json)
        if isinstance(parsed_input, dict) and "id" in parsed_input:
            query_id = str(parsed_input["id"])
        else:
            query_id = hashlib.md5(input_json.encode()).hexdigest()[:12]
    except json.JSONDecodeError:
        query_id = hashlib.md5(input_json.encode()).hexdigest()[:12]

    expected_response = gt_json or ""

    gt_id = _ground_truth_id(input_json, query_id, expected_response, ds_id)
    gt_json_full = json.dumps(
        {
            "ground_truth_id": gt_id,
            "query": input_json,
            "query_id": query_id,
            "expected_response": expected_response,
            "expected_chunks": None,
            "meta": {},
            "dataset_id": ds_id,
        }
    )
    session.sql(f"""
        MERGE INTO TRULENS_GROUND_TRUTH t
        USING (SELECT '{gt_id}' AS GROUND_TRUTH_ID) s
        ON t.GROUND_TRUTH_ID = s.GROUND_TRUTH_ID
        WHEN NOT MATCHED THEN INSERT (GROUND_TRUTH_ID, DATASET_ID, GROUND_TRUTH_JSON)
            VALUES ('{gt_id}', '{ds_id}', $${gt_json_full}$$)
    """).collect()


def fork_dataset(source_dataset_id: str, source_meta: dict, target_name: str):
    """Fork all samples from source into a new dataset."""
    target_ds_id: str = ensure_dataset(target_name, source_meta)
    rows = session.sql(f"""
        SELECT GROUND_TRUTH_JSON
        FROM TRULENS_GROUND_TRUTH
        WHERE DATASET_ID = '{source_dataset_id}'
    """).collect()
    for row in rows:
        gt = json.loads(row["GROUND_TRUTH_JSON"])
        # Recompute IDs for the new dataset
        new_gt_id: str = _ground_truth_id(
            gt["query"],
            gt["query_id"],
            gt.get("expected_response", ""),
            target_ds_id,
        )
        new_gt_json: str = json.dumps(
            {
                **gt,
                "ground_truth_id": new_gt_id,
                "dataset_id": target_ds_id,
            }
        )
        session.sql(f"""
            MERGE INTO TRULENS_GROUND_TRUTH t
            USING (SELECT '{new_gt_id}' AS GROUND_TRUTH_ID) s
            ON t.GROUND_TRUTH_ID = s.GROUND_TRUTH_ID
            WHEN NOT MATCHED THEN INSERT (GROUND_TRUTH_ID, DATASET_ID, GROUND_TRUTH_JSON)
                VALUES ('{new_gt_id}', '{target_ds_id}', $${new_gt_json}$$)
        """).collect()


def delete_samples_as_fork(
    source_dataset_id: str,
    source_meta: dict,
    target_name: str,
    query_ids_to_remove: set[str],
) -> int:
    """Fork minus removed samples."""
    target_ds_id: str = ensure_dataset(target_name, source_meta)
    rows = session.sql(f"""
        SELECT GROUND_TRUTH_JSON
        FROM TRULENS_GROUND_TRUTH
        WHERE DATASET_ID = '{source_dataset_id}'
    """).collect()
    count = 0
    for row in rows:
        gt = json.loads(row["GROUND_TRUTH_JSON"])
        if str(gt.get("query_id", "")) in query_ids_to_remove:
            continue
        new_gt_id = _ground_truth_id(
            gt["query"],
            gt["query_id"],
            gt.get("expected_response", ""),
            target_ds_id,
        )
        new_gt_json: str = json.dumps(
            {
                **gt,
                "ground_truth_id": new_gt_id,
                "dataset_id": target_ds_id,
            }
        )
        session.sql(f"""
            MERGE INTO TRULENS_GROUND_TRUTH t
            USING (SELECT '{new_gt_id}' AS GROUND_TRUTH_ID) s
            ON t.GROUND_TRUTH_ID = s.GROUND_TRUTH_ID
            WHEN NOT MATCHED THEN INSERT (GROUND_TRUTH_ID, DATASET_ID, GROUND_TRUTH_JSON)
                VALUES ('{new_gt_id}', '{target_ds_id}', $${new_gt_json}$$)
        """).collect()
        count += 1
    return count


def delete_dataset(dataset_id: str):
    """Delete a dataset and all its samples."""
    session.sql(f"""
        DELETE FROM TRULENS_GROUND_TRUTH
        WHERE DATASET_ID = '{dataset_id}'
    """).collect()
    session.sql(f"""
        DELETE FROM TRULENS_DATASET
        WHERE DATASET_ID = '{dataset_id}'
    """).collect()


# ── Sidebar ──────────────────────────────────────────────────

st.set_page_config(page_title="Dataset Curator", layout="wide")

datasets = list_datasets()

with st.sidebar:
    st.title("Dataset Curator")

    # st.divider()

    st.markdown("### Select Dataset")

    if not datasets:
        st.warning("No datasets found. Create one below.")
    else:
        # ── Dataset selector (always visible first) ──────
        name_to_dataset = {str(d["name"]): d for d in datasets}
        selected_name = st.selectbox("Dataset", sorted(name_to_dataset.keys()))
        selected = name_to_dataset[selected_name]

    st.divider()

    # ── Add Dataset (at the bottom) ──────────────────────
    st.markdown("### Create New Dataset")
    with st.form("add_dataset_form"):
        add_ds_name = st.text_input(
            "Dataset name",
            placeholder="e.g. sentiment_analysis_v1",
            key="add_ds_name",
        )
        add_ds_meta = st.text_area(
            "Metadata (JSON)",
            value='{\n  "dataset_name": "",\n  "dataset_version": ""\n}',
            height=120,
            key="add_ds_meta",
        )
        add_ds_submitted = st.form_submit_button("Create")

    if add_ds_submitted:
        if not add_ds_name:
            st.error("Name is required.")
        else:
            existing_names = {d["name"] for d in datasets}
            if add_ds_name in existing_names:
                st.error("Dataset with this name already exists.")
            else:
                try:
                    meta = json.loads(add_ds_meta)
                    if not isinstance(meta, dict):
                        st.error("Metadata must be a JSON object.")
                    else:
                        ensure_dataset(add_ds_name, meta)
                        st.success(f"Created '{add_ds_name}'")
                        st.rerun()
                except json.JSONDecodeError as e:
                    st.error(f"Invalid JSON: {e}")

    st.divider()

    # ── Import Dataset from CSV ──────────────────────────
    st.markdown("### Import Dataset")

    st.info("CSV must contain a **query_id** column with unique values.")

    uploaded_file = st.file_uploader(
        "Upload CSV", type=["csv"], key="csv_upload"
    )

    if uploaded_file is not None:
        try:
            import_df = pd.read_csv(uploaded_file).fillna("")

            if "query_id" not in import_df.columns:
                st.error("CSV must contain a `query_id` column.")
            elif import_df["query_id"].duplicated().any():
                dupes = import_df["query_id"][
                    import_df["query_id"].duplicated()
                ].tolist()
                st.error(f"Duplicate query_ids: {dupes}")
            else:
                st.caption(
                    f"{len(import_df)} rows, {len(import_df.columns)} columns"
                )
                st.dataframe(
                    import_df.head(3), use_container_width=True, hide_index=True
                )

                other_cols = [c for c in import_df.columns if c != "query_id"]

                with st.form("import_form"):
                    st.markdown("**Column mapping**")
                    col_mapping = {}
                    for col in other_cols:
                        col_mapping[col] = st.selectbox(
                            f"`{col}`",
                            options=["query", "expected_response"],
                            key=f"map_{col}",
                        )

                    st.markdown("**Dataset settings**")
                    import_ds_name = st.text_input(
                        "Dataset name",
                        placeholder="e.g. sentiment_analysis_v1",
                        key="import_ds_name",
                    )
                    import_ds_meta = st.text_area(
                        "Metadata (JSON)",
                        value='{\n  "dataset_name": "",\n  "dataset_version": ""\n}',
                        height=100,
                        key="import_ds_meta",
                    )
                    import_submitted = st.form_submit_button("Import")

                if import_submitted:
                    existing_names = {d["name"] for d in datasets}
                    if not import_ds_name:
                        st.error("Dataset name is required.")
                    elif import_ds_name in existing_names:
                        st.error("Dataset with this name already exists.")
                    else:
                        try:
                            import_meta = json.loads(import_ds_meta)
                            if not isinstance(import_meta, dict):
                                st.error("Metadata must be a JSON object.")
                            else:
                                query_cols = [
                                    c
                                    for c, role in col_mapping.items()
                                    if role == "query"
                                ]
                                response_cols = [
                                    c
                                    for c, role in col_mapping.items()
                                    if role == "expected_response"
                                ]

                                if not query_cols:
                                    st.error(
                                        "At least one column must be mapped to **query**."
                                    )
                                else:
                                    ds_id = ensure_dataset(
                                        import_ds_name, import_meta
                                    )
                                    imported = 0

                                    for _, row in import_df.iterrows():
                                        query_id = str(row["query_id"])
                                        query_data = {
                                            c: row[c] for c in query_cols
                                        }
                                        query_data["id"] = query_id
                                        query_json = json.dumps(
                                            query_data, default=str
                                        )

                                        if response_cols:
                                            response_data = {
                                                c: row[c] for c in response_cols
                                            }
                                            response_json = json.dumps(
                                                response_data, default=str
                                            )
                                        else:
                                            response_json = ""

                                        gt_id = _ground_truth_id(
                                            query_json,
                                            query_id,
                                            response_json,
                                            ds_id,
                                        )
                                        gt_json_full = json.dumps(
                                            {
                                                "ground_truth_id": gt_id,
                                                "query": query_json,
                                                "query_id": query_id,
                                                "expected_response": response_json,
                                                "expected_chunks": None,
                                                "meta": {},
                                                "dataset_id": ds_id,
                                            }
                                        )
                                        session.sql(f"""
                                            MERGE INTO TRULENS_GROUND_TRUTH t
                                            USING (SELECT '{gt_id}' AS GROUND_TRUTH_ID) s
                                            ON t.GROUND_TRUTH_ID = s.GROUND_TRUTH_ID
                                            WHEN NOT MATCHED THEN INSERT (GROUND_TRUTH_ID, DATASET_ID, GROUND_TRUTH_JSON)
                                                VALUES ('{gt_id}', '{ds_id}', $${gt_json_full}$$)
                                        """).collect()
                                        imported += 1

                                    st.success(
                                        f"Imported {imported} samples into '{import_ds_name}'."
                                    )
                                    st.rerun()

                        except json.JSONDecodeError as e:
                            st.error(f"Invalid metadata JSON: {e}")

        except Exception as e:
            st.error(f"Failed to read CSV: {e}")

    st.divider()

# ── Main area ────────────────────────────────────────────────

if not datasets:
    st.info("Create a dataset using the sidebar to get started.")
    st.stop()

st.header(selected_name)

if selected["meta"]:
    with st.expander("Metadata"):
        st.json(selected["meta"])

df = load_samples(selected["dataset_id"])

if df.empty:
    st.info("No samples in this dataset.")
    # st.stop()

st.divider()

st.subheader(f"Samples ({len(df)})")

event = st.dataframe(
    df[["query_id", "query", "expected_response"]],
    use_container_width=True,
    on_select="rerun",
    selection_mode="multi-row",
    hide_index=True,
)

selected_rows = event.selection.rows if event.selection else []

# Store selected IDs in session state when selection changes
if selected_rows:
    st.session_state.selected_query_ids = df.iloc[list(selected_rows)][
        "query_id"
    ].tolist()
elif "selected_query_ids" in st.session_state and not selected_rows:
    # Clear if selection is explicitly empty
    st.session_state.selected_query_ids = []

if selected_rows and st.session_state.get("selected_query_ids"):
    selected_ids = st.session_state.selected_query_ids
    st.warning(
        f"TruLens datasets are append-only. Removing {len(selected_ids)} sample(s) "
        f"will create a new dataset with the remaining samples."
    )
    delete_target_name = st.text_input(
        "Save as new dataset",
        value=f"{selected_name}_pruned",
    )
    delete_meta_str = st.text_area(
        "Metadata (JSON)",
        value=json.dumps(selected["meta"], indent=2)
        if selected["meta"]
        else "{}",
        height=100,
        key="delete_meta",
    )
    if st.button(f"Remove sample(s) and save as new dataset", type="primary"):
        try:
            delete_meta = json.loads(delete_meta_str)
            if not isinstance(delete_meta, dict):
                st.error("Metadata must be a JSON object.")
            elif delete_target_name in name_to_dataset:
                st.error("Dataset with this name already exists.")
            else:
                query_ids_to_remove = set(selected_ids)
                all_query_ids = set(df["query_id"].tolist())

                if query_ids_to_remove == all_query_ids:
                    st.error(
                        "Cannot remove all samples. Use 'Delete this dataset' instead."
                    )
                else:
                    remaining = delete_samples_as_fork(
                        selected["dataset_id"],
                        delete_meta,
                        delete_target_name,
                        query_ids_to_remove,
                    )
                    st.session_state.selected_query_ids = []
                    st.success(
                        f"Created '{delete_target_name}' with {remaining} samples "
                        f"({len(selected_ids)} removed)."
                    )
                    st.rerun()
        except json.JSONDecodeError as e:
            st.error(f"Invalid metadata JSON: {e}")

st.divider()

st.subheader("Add Sample")

with st.form("add_sample_form"):
    new_input = st.text_area(
        "Input", height=120, placeholder='{"some_text": "..."}'
    )
    new_gt = st.text_area(
        "Ground truth (optional)",
        height=120,
        placeholder='{"sentiment": "positive"}',
    )

    with st.expander("Validation options"):
        check_query_json = st.checkbox("Queries are valid JSON", value=True)
        check_response_json = st.checkbox(
            "Expected responses are valid JSON", value=True
        )
        check_query_keys = st.checkbox(
            "All queries have the same keys", value=True
        )
        check_response_keys = st.checkbox(
            "All expected responses have the same keys", value=True
        )

    add_submitted = st.form_submit_button("Add sample")

if add_submitted:
    errors = []
    warnings = []

    # Validate new input
    parsed_new_input = None
    new_input_keys = None
    new_query_id = None

    try:
        parsed_new_input = json.loads(new_input)
        new_input_keys = (
            set(parsed_new_input.keys())
            if isinstance(parsed_new_input, dict)
            else None
        )

        # Compute the query_id that would be assigned
        if isinstance(parsed_new_input, dict) and "id" in parsed_new_input:
            new_query_id = str(parsed_new_input["id"])
        else:
            new_query_id = hashlib.md5(new_input.encode()).hexdigest()[:12]

        # Check for duplicate query_id
        existing_query_ids = (
            set(df["query_id"].tolist()) if not df.empty else set()
        )
        if new_query_id in existing_query_ids:
            errors.append(
                f"Duplicate ID: A sample with query_id `{new_query_id}` already exists in this dataset."
            )

    except json.JSONDecodeError as e:
        errors.append(f"New input: Invalid JSON - {e}")

    if new_gt.strip():
        try:
            parsed_new_gt = json.loads(new_gt)
            new_gt_keys = (
                set(parsed_new_gt.keys())
                if isinstance(parsed_new_gt, dict)
                else None
            )
        except json.JSONDecodeError as e:
            errors.append(f"New ground truth: Invalid JSON - {e}")
            new_gt_keys = None
    else:
        new_gt_keys = None

    # Validate existing samples
    query_keys_list = []
    response_keys_list = []

    for idx, row in df.iterrows():
        query_id = row["query_id"]

        if check_query_json:
            try:
                parsed = json.loads(row["query"])
                if isinstance(parsed, dict):
                    query_keys_list.append((query_id, set(parsed.keys())))
            except json.JSONDecodeError as e:
                errors.append(f"Query `{query_id}`: Invalid JSON - {e}")

        if check_response_json and row["expected_response"]:
            try:
                parsed = json.loads(row["expected_response"])
                if isinstance(parsed, dict):
                    response_keys_list.append((query_id, set(parsed.keys())))
            except json.JSONDecodeError as e:
                errors.append(f"Response `{query_id}`: Invalid JSON - {e}")

    # Check key consistency including new sample
    if check_query_keys and new_input_keys:
        if query_keys_list:
            base_id, base_keys = query_keys_list[0]
            if new_input_keys != base_keys:
                missing = base_keys - new_input_keys
                extra = new_input_keys - base_keys
                msg = f"New input keys differ from `{base_id}`"
                if missing:
                    msg += f" (missing: {missing})"
                if extra:
                    msg += f" (extra: {extra})"
                warnings.append(msg)
        for query_id, keys in query_keys_list[1:]:
            base_id, base_keys = query_keys_list[0]
            if keys != base_keys:
                missing = base_keys - keys
                extra = keys - base_keys
                msg = f"Query `{query_id}` keys differ from `{base_id}`"
                if missing:
                    msg += f" (missing: {missing})"
                if extra:
                    msg += f" (extra: {extra})"
                warnings.append(msg)

    if check_response_keys and new_gt_keys:
        if response_keys_list:
            base_id, base_keys = response_keys_list[0]
            if new_gt_keys != base_keys:
                missing = base_keys - new_gt_keys
                extra = new_gt_keys - base_keys
                msg = f"New ground truth keys differ from `{base_id}`"
                if missing:
                    msg += f" (missing: {missing})"
                if extra:
                    msg += f" (extra: {extra})"
                warnings.append(msg)
        for query_id, keys in response_keys_list[1:]:
            base_id, base_keys = response_keys_list[0]
            if keys != base_keys:
                missing = base_keys - keys
                extra = keys - base_keys
                msg = f"Response `{query_id}` keys differ from `{base_id}`"
                if missing:
                    msg += f" (missing: {missing})"
                if extra:
                    msg += f" (extra: {extra})"
                warnings.append(msg)

    if errors:
        st.error(f"**{len(errors)} error(s) found - sample not added:**")
        for e in errors:
            st.write(f"- {e}")
    elif warnings:
        st.warning(
            f"**{len(warnings)} inconsistency(ies) found - sample not added:**"
        )
        for w in warnings:
            st.write(f"- {w}")
    else:
        add_sample(
            selected_name,
            selected["meta"],
            new_input,
            new_gt.strip() if new_gt.strip() else None,
        )
        st.success("Sample added.")
        st.rerun()

st.divider()

st.subheader("Fork Dataset")

with st.form("fork_form"):
    fork_new_name = st.text_input(
        "New dataset name",
        placeholder="e.g. sentiment_analysis_v2",
        key="fork_name",
    )
    fork_meta_str = st.text_area(
        "Metadata (JSON)",
        value=json.dumps(selected["meta"], indent=2)
        if selected["meta"]
        else "{}",
        height=100,
        key="fork_meta",
    )
    fork_submitted = st.form_submit_button("Fork")

if fork_submitted:
    try:
        fork_meta = json.loads(fork_meta_str)
        if not isinstance(fork_meta, dict):
            st.error("Metadata must be a JSON object.")
        elif not fork_new_name:
            st.error("Name is required.")
        elif fork_new_name in name_to_dataset:
            st.error("Dataset with this name already exists.")
        else:
            fork_dataset(selected["dataset_id"], fork_meta, fork_new_name)
            st.success(f"Forked to '{fork_new_name}'")
            st.rerun()
    except json.JSONDecodeError as e:
        st.error(f"Invalid metadata JSON: {e}")

st.divider()

st.subheader("Remove Dataset")

if "confirm_delete" not in st.session_state:
    st.session_state.confirm_delete = False

if not st.session_state.confirm_delete:
    if st.button(
        "Delete this dataset", type="primary", use_container_width=True
    ):
        st.session_state.confirm_delete = True
        st.rerun()
else:
    st.error(
        f"⚠️ Are you sure you want to delete **{selected_name}**? This action cannot be undone."
    )
    col1, col2 = st.columns(2)
    with col1:
        if st.button(
            "Yes, delete permanently", type="primary", use_container_width=True
        ):
            delete_dataset(selected["dataset_id"])
            st.session_state.confirm_delete = False
            st.success(f"Dataset '{selected_name}' deleted.")
            st.rerun()
    with col2:
        if st.button("Cancel", use_container_width=True):
            st.session_state.confirm_delete = False
            st.rerun()
