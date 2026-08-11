import argparse
import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = (
    PROJECT_ROOT / "stock_data/processed/labeled_data_multiperiod_T2.parquet"
)
DEFAULT_SENTIMENT_DIR = PROJECT_ROOT / "stock_data/processed/sentiment_data"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "experiment/LLM_generated_alphas/alpha_evaluation_v2"
)
DEFAULT_TRAIN_START = "2022-05-01"
DEFAULT_TRAIN_END = "2024-12-31"
DEFAULT_VALIDATION_START = "2025-02-01"
DEFAULT_VALIDATION_END = "2025-06-30"
ALPHA_PATTERN = re.compile(r"^alpha_\d+$")
CODE_BLOCK_PATTERN = re.compile(r"```python\s*(.*?)```", re.DOTALL | re.IGNORECASE)
SENTIMENT_COLUMNS = [
    "content_sent_pos",
    "content_sent_neg",
    "title_sent_pos",
    "title_sent_neg",
    "content_sent_pos_disc",
    "content_sent_neg_disc",
    "title_sent_pos_disc",
    "title_sent_neg_disc",
]

ALLOWED_NAMES = {"df", "np", "pd", "abs"}
ALLOWED_CALLS = {
    "abs",
    "astype",
    "clip",
    "ewm",
    "exp",
    "ffill",
    "fillna",
    "log",
    "log1p",
    "maximum",
    "mean",
    "minimum",
    "pct_change",
    "rank",
    "replace",
    "rolling",
    "shift",
    "sign",
    "std",
    "sum",
    "where",
}


def extract_python_code(response):
    blocks = CODE_BLOCK_PATTERN.findall(response)
    if len(blocks) != 1:
        raise ValueError(f"Found {len(blocks)}.")
    return blocks[0].strip()


def _assigned_name(target):
    if isinstance(target, ast.Name):
        return target.id
    if (
        isinstance(target, ast.Subscript)
        and isinstance(target.value, ast.Name)
        and target.value.id == "df"
    ):
        key = target.slice
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            return key.value
    raise ValueError("Assignments must target df['alpha_N'].")


def validate_alpha_code(code):
    tree = ast.parse(code, mode="exec")
    assigned = set()
    alpha_names = []

    for statement in tree.body:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            raise ValueError("Generated code may contain only simple assignments.")
        name = _assigned_name(statement.targets[0])
        assigned.add(name)
        if ALPHA_PATTERN.fullmatch(name):
            alpha_names.append(name)

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError("Dunder attribute access is not allowed.")
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in ALLOWED_NAMES and node.id not in assigned:
                raise ValueError(f"Unsupported name in generated code: {node.id}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                call_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                call_name = node.func.attr
            else:
                raise ValueError("Unsupported callable in generated code.")
            if call_name not in ALLOWED_CALLS:
                raise ValueError(f"Unsupported function call: {call_name}")

    alpha_names = sorted(set(alpha_names), key=lambda value: int(value.split("_")[1]))
    if not alpha_names:
        raise ValueError("Generated code did not assign any df['alpha_N'] columns.")
    return tree, alpha_names


def apply_generated_alpha_code(df, response):
    code = extract_python_code(response)
    tree, alpha_names = validate_alpha_code(code)
    evaluated = df.copy()
    namespace = {
        "df": evaluated,
        "np": np,
        "pd": pd,
        "abs": abs,
        "__builtins__": {},
    }
    exec(compile(tree, "<llm-generated-alpha>", "exec"), namespace, namespace)
    evaluated = namespace["df"]
    missing = [column for column in alpha_names if column not in evaluated.columns]
    if missing:
        raise ValueError(f"Alpha code did not create expected columns: {missing}")
    for column in alpha_names:
        evaluated[column] = pd.to_numeric(evaluated[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
    return evaluated, alpha_names


def calculate_univariate_auc(score, label):
    paired = pd.DataFrame({"score": score,"label": label})
    paired["score"] = pd.to_numeric(paired["score"], errors="coerce")
    paired["label"] = pd.to_numeric(paired["label"], errors="coerce")
    paired = (paired.replace([np.inf, -np.inf], np.nan).dropna())
    paired = paired[paired["label"].isin([0, 1])]
    if (paired["label"].nunique() < 2 or paired["score"].nunique() < 2):
        return np.nan, len(paired)
    auc = roc_auc_score(paired["label"],paired["score"])
    return float(auc), len(paired)


def evaluate_alpha_columns(
    df,
    alpha_columns,
    label_col="label",
    time_col="time",
    train_start=DEFAULT_TRAIN_START,
    train_end=DEFAULT_TRAIN_END,
    validation_start=DEFAULT_VALIDATION_START,
    validation_end=DEFAULT_VALIDATION_END,
    upper_auc=0.70,
    lower_auc=0.30,
):
    if not 0 <= lower_auc < 0.5 < upper_auc <= 1:
        raise ValueError("")
    required = [time_col, label_col, *alpha_columns]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError("")

    data = df.copy()
    data[time_col] = pd.to_datetime(data[time_col], errors="coerce")
    train = data[data[time_col].between(pd.Timestamp(train_start), pd.Timestamp(train_end))]
    validation = data[
        data[time_col].between(pd.Timestamp(validation_start), pd.Timestamp(validation_end))
    ]
    rows = []
    for alpha in alpha_columns:
        train_auc, n_train = calculate_univariate_auc(train[alpha], train[label_col])
        validation_auc, n_validation = calculate_univariate_auc(
            validation[alpha], validation[label_col]
        )
        accepted = bool(np.isfinite(train_auc) and (train_auc >= upper_auc or train_auc <= lower_auc)
        )
        direction = 1 if np.isfinite(train_auc) and train_auc >= 0.5 else -1
        rows.append(
            {
                "alpha": alpha,
                "train_auc": train_auc,
                "train_auc_strength": (
                    max(train_auc, 1 - train_auc) if np.isfinite(train_auc) else np.nan
                ),
                "direction": "positive" if direction == 1 else "negative",
                "accepted": accepted,
                "n_train": n_train,
                "validation_auc": validation_auc,
                "validation_auc_strength": (
                    max(validation_auc, 1 - validation_auc)
                    if np.isfinite(validation_auc)
                    else np.nan
                ),
                "n_validation": n_validation,
                "upper_auc_gate": upper_auc,
                "lower_auc_gate": lower_auc,
            }
        )
    return pd.DataFrame(rows)


def build_generation_evaluation_data(
    ticker,
    sentiment_data,
    data_path=DEFAULT_DATA_PATH,
    return_col="return_T1_to_T2",
    label_threshold=0.01,
):
    labeled = pd.read_parquet(data_path)
    required = {"time", "ticker", return_col}
    missing = sorted(required - set(labeled.columns))
    if missing:
        raise ValueError(f"Labeled data is missing columns: {missing}")
    labeled["ticker"] = labeled["ticker"].astype(str).str.upper()
    labeled = labeled[labeled["ticker"].eq(str(ticker).upper())].copy()
    labeled["time"] = pd.to_datetime(labeled["time"], errors="coerce")

    generated_input = sentiment_data.reset_index() if "time" not in sentiment_data.columns else sentiment_data.copy()
    generated_input["time"] = pd.to_datetime(generated_input["time"], errors="coerce")
    generated_input = generated_input.drop(columns=[return_col, "label"], errors="ignore")
    generated_input = generated_input.drop_duplicates("time", keep="last")
    target = labeled[["time", return_col]].drop_duplicates("time", keep="last")
    data = generated_input.merge(target, on="time", how="inner", validate="one_to_one")
    target_return = pd.to_numeric(data[return_col], errors="coerce")
    data["label"] = pd.Series(pd.NA, index=data.index, dtype="Int8")
    valid_target = target_return.notna()
    data.loc[valid_target, "label"] = (
        target_return.loc[valid_target] >= label_threshold
    ).astype("int8")
    return data.sort_values("time").reset_index(drop=True)


def evaluate_generated_response(response, evaluation_data, **kwargs):
    label_col = kwargs.get("label_col", "label")
    if label_col not in evaluation_data.columns:
        raise ValueError(f"Evaluation data is missing label column: {label_col}")

    # Never expose the target or any forward-return column to generated code.
    # This makes direct target leakage fail during formula execution.
    target = evaluation_data[label_col].copy()
    hidden_columns = [
        column
        for column in evaluation_data.columns
        if column == label_col or column.startswith("return_")
    ]
    feature_data = evaluation_data.drop(columns=hidden_columns)
    evaluated, alpha_columns = apply_generated_alpha_code(feature_data, response)
    evaluated[label_col] = target.reindex(evaluated.index)
    return evaluate_alpha_columns(evaluated, alpha_columns, **kwargs)


def filter_response_to_accepted_alphas(response, accepted_alphas):
    code = extract_python_code(response)
    tree, _ = validate_alpha_code(code)
    accepted = set(accepted_alphas)
    statements = []
    for statement in tree.body:
        name = _assigned_name(statement.targets[0])
        if name in accepted:
            statements.append(ast.unparse(statement))
    body = (
        "\n".join(statements)
        if statements
        else "# No alpha passed the train AUC."
    )
    return f"```python\n{body}\n```\n"


def extract_accepted_alpha_expressions(response, accepted_alphas):
    """Extract accepted right-hand-side expressions in source order."""
    code = extract_python_code(response)
    tree, _ = validate_alpha_code(code)
    accepted = set(accepted_alphas)
    expressions = []
    for statement in tree.body:
        name = _assigned_name(statement.targets[0])
        if name in accepted:
            for node in ast.walk(statement.value):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    if node.id not in ALLOWED_NAMES:
                        raise ValueError(
                            f"Accepted {name} depends on helper variable {node.id}; "
                            "alpha expressions must be self-contained."
                        )
                if (isinstance(node, ast.Subscript)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "df"
                    and isinstance(node.slice, ast.Constant)
                    and isinstance(node.slice.value, str)
                    and ALPHA_PATTERN.fullmatch(node.slice.value)
                ):
                    raise ValueError(
                        f"Accepted {name} depends on {node.slice.value}; "
                        "alpha expressions must be independent."
                    )
            expressions.append((name, ast.unparse(statement.value)))
    return expressions


def build_remapped_alpha_response(expressions):
    assignments = [
        f"df['alpha_{index}'] = {expression}"
        for index, expression in enumerate(expressions, start=1)
    ]
    body = "\n".join(assignments)
    return f"```python\n{body}\n```\n"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("response_path", type=Path)
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--sentiment-dir", type=Path, default=DEFAULT_SENTIMENT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--return-col", default="return_T1_to_T2")
    parser.add_argument("--label-threshold", type=float, default=0.01)
    parser.add_argument("--upper-auc", type=float, default=0.70)
    parser.add_argument("--lower-auc", type=float, default=0.30)
    parser.add_argument("--train-start", default=DEFAULT_TRAIN_START)
    parser.add_argument("--train-end", default=DEFAULT_TRAIN_END)
    parser.add_argument("--validation-start", default=DEFAULT_VALIDATION_START)
    parser.add_argument("--validation-end", default=DEFAULT_VALIDATION_END)
    return parser.parse_args()


def main():
    args = parse_args()
    sentiment_path = args.sentiment_dir / f"{args.ticker.upper()}_sentiment_features.csv"
    sentiment = pd.read_csv(sentiment_path)
    data = build_generation_evaluation_data(
        args.ticker,
        sentiment,
        data_path=args.data_path,
        return_col=args.return_col,
        label_threshold=args.label_threshold,
    )
    response = args.response_path.read_text(encoding="utf-8")
    result = evaluate_generated_response(
        response,
        data,
        upper_auc=args.upper_auc,
        lower_auc=args.lower_auc,
        train_start=args.train_start,
        train_end=args.train_end,
        validation_start=args.validation_start,
        validation_end=args.validation_end,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"{args.ticker.upper()}_alpha_auc.csv"
    result.to_csv(output_path, index=False)
    metadata_path = output_path.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(
            {
                "ticker": args.ticker.upper(),
                "accepted_alphas": result.loc[result["accepted"], "alpha"].tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(result.to_string(index=False))
    print(f"Saved evaluation to {output_path}")


if __name__ == "__main__":
    main()
