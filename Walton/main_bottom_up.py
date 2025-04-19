import glob
import json
import os
from typing import TypedDict, Literal

from openai import OpenAI
from tqdm import tqdm
from pydantic import BaseModel
import pandas as pd
from dotenv import load_dotenv

from prompts_scheme import Scheme
from prompts_bottom_up import system_prompt_bottom_up

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_APIKEY"))
model = "gpt-4o-mini"  # "gpt-4o"

# For strutured GPT output
type SelectedScheme = Literal[
    "Argument from example",
    "Argument from consequences",
    "Practical reasoning",
    "Argument from cause to effect",
    "Argument from sign",
    "Argument from verbal classification",
]

selected_schemes: list[SelectedScheme] = [
    "Argument from example",
    "Argument from consequences",
    "Practical reasoning",
    "Argument from cause to effect",
    "Argument from sign",
    "Argument from verbal classification",
]


class Input(TypedDict):
    dialogs: list[str]
    schemes: dict[str, list[str]]


class OutputModel(BaseModel):
    answer: bool
    reason: str


def classifier(speaker: str, scheme: Scheme, dialog: str):
    completion = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "system",
                "content": system_prompt_bottom_up(speaker, scheme),
            },
            {
                "role": "user",
                "content": dialog,
            },
        ],
        response_format=OutputModel,
    )
    response = completion.choices[0].message.parsed
    if not response:
        raise ValueError
    response = response.model_dump()

    return {
        "answer": response["answer"],
        "reason": response["reason"] if response["answer"] else "",
    }


speakers = ["CLINTON", "TRUMP"]
metrics = {
    scheme: pd.DataFrame(0, index=[True, False], columns=[True, False])
    for scheme in selected_schemes
}


def main(file: str):
    global metrics
    result = {}
    with open(file, "r") as f:
        data: Input = json.load(f)
        result["dialogs"] = data["dialogs"]

        dialog_str = "\n".join(data["dialogs"])

        for speaker in speakers:
            result[speaker] = {}
            for scheme in selected_schemes:
                result[speaker][scheme] = classifier(speaker, scheme, dialog_str)
                result[speaker][scheme]["ground"] = scheme in data["schemes"].get(
                    speaker, []
                )
                metrics[scheme].loc[result[speaker][scheme]["ground"]][
                    result[speaker][scheme]["answer"]
                ] += 1

    with open(file.replace("dataset", "results"), "w") as f:
        json.dump(result, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    target = "US2016G1tvWALTON_Dialog"
    for file in tqdm(glob.glob(f"dataset/{target}/*.json")):
        main(file)

    with pd.ExcelWriter(f"results/{target}.xlsx") as writer:
        for key in metrics:
            metrics[key].loc["Total"] = metrics[key].sum(numeric_only=True, axis=0)
            metrics[key].loc[:, "Total"] = metrics[key].sum(numeric_only=True, axis=1)
            metrics[key].to_excel(writer, sheet_name=key)
