import ast
import os
import re
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / "experiment" / "LLM_generated_alphas" / ".env"
alphas_list = (ROOT / "experiment" / "LLM_generated_alphas" / "alphas_100_v12"/ "full_alphas.txt")
thinking = (ROOT / "experiment" / "LLM_generated_alphas" / "alphas_100_v12"/ "thinking.txt")
alphas_importance = ROOT / "experiment" / "LLM_generated_alphas" / "results_v37_polarity_score" / "alphas_importance.csv"
explain_alpha_output = ROOT / "experiment" / "LLM_generated_alphas" / "results_v37_polarity_score" / "explain_alpha_output.csv"

load_dotenv(ENV_PATH)


def _extract_alpha_formulas(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    code_blocks = re.findall(r"```python\s*(.*?)```", text, flags=re.DOTALL)
    if not code_blocks:
        print(f"Warning: No Python code block found in {path}")

    formulas: dict[str, str] = {}
    for code in code_blocks:
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            print(f"Warning: Invalid Python code in {path}: {exc}")
            continue

        for node in tree.body:
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue

            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if not (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "df"
                ):
                    continue

                key = target.slice
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    alpha_name = key.value
                    if re.fullmatch(r"alpha_\d+", alpha_name):
                        formula = ast.get_source_segment(code, node)
                        if formula is not None:
                            formulas[alpha_name] = formula.strip()
    return formulas

def explain_alpha() -> None:
    formulas = _extract_alpha_formulas(alphas_list)
    alphas_using = pd.read_csv(alphas_importance)
    cot = thinking.read_text(encoding="utf-8")
    source = alphas_list.read_text(encoding="utf-8")
    explain_alpha_output.parent.mkdir(parents=True, exist_ok=True)
    client = ChatOpenAI(
        api_key=os.environ["FPT_KEY"],
        base_url=os.environ["BASE_URL"],
        model=os.environ["MODEL"],
        temperature=0.6,
        reasoning_effort="high",
        extra_body={
            "thinking": {
                "type": "enabled"
                }
            },
        )
    for row in alphas_using.itertuples(index=False):
        ticker = str(row.ticker).strip()
        print(f"Processing ticker: {ticker}, alphas: {row.alphas}")
        alpha_names = re.findall(r"alpha_\d+", str(row.alphas))

        for alpha_name in alpha_names:
            formula = formulas.get(alpha_name)

            prompt = (
                f"Explain the financial hypothesis behind {alpha_name}, selected for "
                f"ticker {ticker}. Be concise and explain the expected signal direction "
                "and the role of each component. Use the source code to resolve "
                "intermediate variables; distinguish hypotheses from established results.\n\n"
                f"Formula:\n{formula}\n\n"
                f"Source code:\n{source}\n\n"
                f"Research notes:\n{cot}"
            )
            response = client.invoke(prompt)
            print(
                f"Ticker: {ticker}, Alpha: {alpha_name}, "
                f"Explanation: {response.content}"
            )
            response_df = pd.DataFrame(
                {
                    "ticker": [ticker],
                    "alpha_name": [alpha_name],
                    "formula": [formula],
                    "explanation": [response.content],
                }
            )
            response_df.to_csv(explain_alpha_output, mode="a", header=False, index=False)

if __name__ == "__main__":
    explain_alpha()
