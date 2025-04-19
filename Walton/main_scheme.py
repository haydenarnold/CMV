import glob
import json
import os
from typing import TypedDict, Literal

from openai import OpenAI
from tqdm import tqdm
from pydantic import BaseModel
import pandas as pd
from dotenv import load_dotenv

from prompts_scheme import Scheme, system_prompt_inference

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_APIKEY"))
model = "gpt-4.1-mini"  # "gpt-4o"


# For strutured GPT output
type SelectedScheme = Literal[
    "Argument from example",
    "Argument from cause to effect",
    "Argument from consequences",
    "Argument from sign",
    "Argument from verbal classification",
    "Generic ad hominem",
    "Circumstantial ad hominem",
    "Pragmatic argument from alternatives",
    "Argument from values",
    "Default Inference",
    "Argument from position to know",
    "Argument from alternatives",
    "Argument from bias",
    "Argument from analogy",
    "Argument from popular opinion",
    "Argument from danger appeal",
    "Argument from popular practice",
]

selected_schemes: list[SelectedScheme] = [
    "Argument from example",
    "Argument from cause to effect",
    "Argument from consequences",
    "Argument from sign",
    "Argument from verbal classification",
    "Generic ad hominem",
    "Circumstantial ad hominem",
    "Pragmatic argument from alternatives",
    "Argument from values",
    "Default Inference",
    "Argument from position to know",
    "Argument from alternatives",
    "Argument from bias",
    "Argument from analogy",
    "Argument from popular opinion",
    "Argument from danger appeal",
    "Argument from popular practice",
]


class Inference(TypedDict):
    premises: list[str]
    claim: str
    scheme: str
    timestamp: str


class InferenceOutput(Inference):
    answer: SelectedScheme
    correct: bool


class OutputModel(BaseModel):
    answer: SelectedScheme


def classifier(premises: list[str], claim: str):
    completion = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": system_prompt_inference(),
            },
            {
                "role": "user",
                "content": f"""
                    Premises: {premises},
                    Conclusion: {claim}
                """,
            },
        ],
        response_format=OutputModel,
    )
    response = completion.choices[0].message.parsed
    if not response:
        raise ValueError
    response = response.model_dump()

    return response["answer"]


metrics = pd.DataFrame(0, index=selected_schemes, columns=selected_schemes)


def main(file: str):
    global metrics

    results = []
    with open(file, "r") as f:
        inferences: list[Inference] = json.load(f)
        for inf in inferences:
            if (
                scheme := inf["scheme"]
            ) not in selected_schemes:  # Pass if the ground truth is not a scheme of interest
                continue
            answer: SelectedScheme = classifier(inf["premises"], inf["claim"])
            result: InferenceOutput = {
                **inf,
                "answer": answer,
                "correct": scheme == answer,
            }
            results.append(result)

            metrics[scheme][answer] += 1

    with open(file.replace("dataset", "results"), "w") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    target = "US2016G1tvWALTON_Inference"
    for file in tqdm(glob.glob(f"dataset/{target}/*.json")):
        main(file)

    metrics.loc["Total"] = metrics.sum(numeric_only=True, axis=0)
    metrics.loc[:, "Total"] = metrics.sum(numeric_only=True, axis=1)
    metrics.to_excel(f"results/{target}.xlsx")
