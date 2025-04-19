import glob
import json
import os
from typing import TypedDict, Literal, Tuple, cast

from openai import OpenAI
from tqdm import tqdm
from pydantic import BaseModel
import pandas as pd
from dotenv import load_dotenv

from scheme_full import SchemeFull, scheme_full
from prompts_decision_tree import Step, system_prompt, decision_tree

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_APIKEY"))
model = "gpt-4o-mini"  # "gpt-4o"


class Inference(TypedDict):
    premises: list[str]
    claim: str
    scheme: SchemeFull
    timestamp: str


class InferenceOutput(Inference):
    scheme_answer: SchemeFull
    scheme_correct: bool
    iteration: int


class DecisionOutputModel(BaseModel):
    answer: Literal[0, 1]


def classifier_step(premises: list[str], claim: str, step: Step) -> Step | SchemeFull:
    completion = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": system_prompt(step),
            },
            {
                "role": "user",
                "content": f"""
                    Premises: {premises},
                    Conclusion: {claim}
                """,
            },
        ],
        response_format=DecisionOutputModel,
    )
    response = completion.choices[0].message.parsed
    if not response:
        raise ValueError
    response = response.model_dump()
    answer = response["answer"]

    return decision_tree[step]["nexts"][answer]


def classifier(premises: list[str], claim: str) -> Tuple[SchemeFull, int]:
    step: Step | SchemeFull = "1"
    iteration = 0

    while step in decision_tree:
        step = classifier_step(premises, claim, step)
        iteration += 1

    return cast(SchemeFull, step), iteration


metrics = pd.DataFrame(0, index=scheme_full, columns=scheme_full)


def main(file: str):
    global metrics

    results = []
    with open(file, "r") as f:
        inferences: list[Inference] = json.load(f)
        for inf in inferences:
            # Original paper did not specify the fallback condition of decision tree.
            if inf["scheme"] == "Default Inference":
                continue
            scheme_answer, iteration = classifier(inf["premises"], inf["claim"])
            result: InferenceOutput = {
                **inf,
                "scheme_answer": scheme_answer,
                "scheme_correct": inf["scheme"] == scheme_answer,
                "iteration": iteration,
            }
            results.append(result)

            metrics.loc[inf["scheme"]][scheme_answer] += 1

    with open(file.replace("dataset", "results"), "w") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    target = "US2016G1tvWALTON_Decision_Tree"
    if not os.path.isdir(f"results/{target}"):
        os.mkdir(f"results/{target}")

    for file in tqdm(glob.glob(f"dataset/{target}/*.json")):
        main(file)

    metrics.loc["Total"] = metrics.sum(numeric_only=True, axis=0)
    metrics.loc[:, "Total"] = metrics.sum(numeric_only=True, axis=1)
    metrics.to_excel(f"results/{target}.xlsx")
