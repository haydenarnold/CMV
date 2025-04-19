import glob
import json
import os
from typing import TypedDict, Tuple

from openai import OpenAI
from tqdm import tqdm
from pydantic import BaseModel
import pandas as pd
from dotenv import load_dotenv

from prompts_scheme import Scheme, schemes
from prompts_category import (
    Category,
    system_prompt_category,
    system_prompt_category_scheme,
    system_prompt_category_scheme_new,
    categories,
)

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_APIKEY"))
model = "gpt-4.1-mini"  # "gpt-4o"


class Inference(TypedDict):
    premises: list[str]
    claim: str
    category: Category
    scheme: Scheme
    timestamp: str


class InferenceOutput(Inference):
    category_answer: Category
    scheme_answer: Scheme
    category_correct: bool
    scheme_correct: bool


class CategoryOutputModel(BaseModel):
    answer: Category


def category_classifier(premises: list[str], claim: str) -> Category:
    completion = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": system_prompt_category(),
            },
            {
                "role": "user",
                "content": f"""
                    Premises: {premises},
                    Conclusion: {claim}
                """,
            },
        ],
        response_format=CategoryOutputModel,
    )
    response = completion.choices[0].message.parsed
    if not response:
        raise ValueError
    response = response.model_dump()
    return response["answer"]


def scheme_classifier(premises: list[str], claim: str, category: Category) -> Scheme:
    completion = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": system_prompt_category(),
            },
            {
                "role": "user",
                "content": f"""
                    Premises: {premises},
                    Conclusion: {claim}
                """,
            },
            {
                "role": "assistant",
                "content": f"""
                    {{
                        answer: {category}
                    }}
                """,
            },
            {
                "role": "user",
                "content": system_prompt_category_scheme(category),
            },
        ],
        response_format=categories[category]["output_model"],
    )
    response = completion.choices[0].message.parsed
    if not response:
        raise ValueError
    response = response.model_dump()
    return response["answer"]


def scheme_classifier_new(
    premises: list[str], claim: str, category: Category
) -> Scheme:
    completion = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": system_prompt_category_scheme_new(category),
            },
            {
                "role": "user",
                "content": f"""
                    Premises: {premises},
                    Conclusion: {claim}
                """,
            },
        ],
        response_format=categories[category]["output_model"],
    )
    response = completion.choices[0].message.parsed
    if not response:
        raise ValueError
    response = response.model_dump()
    return response["answer"]


def classifier(
    premises: list[str],
    claim: str,
    category_only=False,
    category_for_scheme_only: Category | None = None,
) -> Tuple[Category, Scheme]:
    if category_only and category_for_scheme_only:
        raise ValueError("Catgory only and scheme only are incompatible")

    category = category_for_scheme_only or category_classifier(premises, claim)

    if category_only or category == "Default Category":
        return (category, "Default Inference")

    scheme = scheme_classifier(premises, claim, category)
    # scheme = scheme_classifier_new(premises, claim, category)

    return (category, scheme)


category_metrics = pd.DataFrame(0, index=categories, columns=categories)
scheme_metrics = pd.DataFrame(0, index=schemes, columns=schemes)


def main(file: str):
    global category_metrics, category_metrics

    results = []
    with open(file, "r") as f:
        inferences: list[Inference] = json.load(f)
        for inf in inferences:
            category_answer, scheme_answer = classifier(inf["premises"], inf["claim"])
            result: InferenceOutput = {
                **inf,
                "category_answer": category_answer,
                "scheme_answer": scheme_answer,
                "category_correct": inf["category"] == category_answer,
                "scheme_correct": inf["scheme"] == scheme_answer,
            }
            results.append(result)

            category_metrics.loc[inf["category"]][category_answer] += 1
            scheme_metrics.loc[inf["scheme"]][scheme_answer] += 1

    with open(file.replace("dataset", "results"), "w") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    target = "US2016G1tvWALTON_Category"
    if not os.path.isdir(f"results/{target}"):
        os.mkdir(f"results/{target}")

    for file in tqdm(glob.glob(f"dataset/{target}/*.json")):
        main(file)

    with pd.ExcelWriter(f"results/{target}.xlsx") as writer:
        category_metrics.loc["Total"] = category_metrics.sum(numeric_only=True, axis=0)
        category_metrics.loc[:, "Total"] = category_metrics.sum(
            numeric_only=True, axis=1
        )
        category_metrics.to_excel(writer, sheet_name="category")

        scheme_metrics.loc["Total"] = scheme_metrics.sum(numeric_only=True, axis=0)
        scheme_metrics.loc[:, "Total"] = scheme_metrics.sum(numeric_only=True, axis=1)
        scheme_metrics.to_excel(writer, sheet_name="scheme")
