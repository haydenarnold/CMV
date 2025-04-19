import json
import glob
from typing import TypedDict, Literal, TypeVar


class Node(TypedDict):
    text: str
    type: Literal["L", "I", "RA", "CA", "MA", "TA", "YA"]
    nodeID: str
    scheme: str
    timestamp: str


class Edge(TypedDict):
    fromID: str
    toID: str


class Inference(TypedDict):
    premises: list[str]
    claim: str
    scheme: str
    timestamp: str


class InferenceOutput(Inference):
    category: str


T = TypeVar("T", Node, Edge)

scheme_to_category = {
    "Argument from sign": "Discovery arguments",
    "Practical reasoning": "Practical reasoning",
    "Argument from consequences": "Practical reasoning",
    "Argument from values": "Practical reasoning",
    "Pragmatic argument from alternatives": "Practical reasoning",
    "Argument from alternatives": "Practical reasoning",
    "Argument from danger appeal": "Practical reasoning",
    "Argument from example": "Arguments applying rules to case",
    "Argument from cause to effect": "Arguments applying rules to case",
    "Argument from verbal classification": "Arguments applying rules to case",
    "Argument from analogy": "Arguments applying rules to case",
    "Generic ad hominem": "Source-based arguments",
    "Circumstantial ad hominem": "Source-based arguments",
    "Argument from position to know": "Source-based arguments",
    "Argument from bias": "Source-based arguments",
    "Argument from popular opinion": "Source-based arguments",
    "Argument from popular practice": "Source-based arguments",
}


def main(file: str):
    inferences: list[Inference] = []

    with open(file, "r") as f:
        data: list[Inference] = json.load(f)

    for item in data:
        inference: InferenceOutput = {
            **item,
            "category": scheme_to_category.get(item["scheme"], "Default Category"),
        }
        inferences.append(inference)

    inferences = sorted(inferences, key=lambda x: x["timestamp"])

    with open(
        file.replace(
            "US2016G1tvWALTON_Inference", "US2016G1tvWALTON_Category_From_Inference"
        ),
        "w",
    ) as f:
        json.dump(inferences, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    for file in glob.glob("dataset/US2016G1tvWALTON_Inference/*.json"):
        main(file)
