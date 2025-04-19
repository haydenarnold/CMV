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
    category: str
    timestamp: str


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


def findItem(items: list[T], key: str, value: str) -> T | None:
    for item in items:
        if item.get(key) == value:
            return item
    return None


def findItems(items: list[T], key: str, value: str) -> list[T]:
    return [item for item in items if item.get(key) == value]


def main(file: str):
    inferences: list[Inference] = []

    with open(file, "r") as f:
        data = json.load(f)
        nodes: list[Node] = data["nodes"]
        edges: list[Edge] = data["edges"]

        for node in nodes:
            if node["type"] != "RA":
                continue
            edges_from_premise = findItems(edges, "toID", node["nodeID"])
            premise_ids = [edge["fromID"] for edge in edges_from_premise]
            premise_nodes = [findItem(nodes, "nodeID", id) for id in premise_ids]
            premises = [
                p["text"] for p in premise_nodes if p is not None and p["type"] != "YA"
            ]

            edge_to_claim = findItem(edges, "fromID", node["nodeID"])
            if not edge_to_claim:
                continue
            claim_id = edge_to_claim["toID"]
            claim_node = findItem(nodes, "nodeID", claim_id)
            if not claim_node:
                continue
            claim = claim_node["text"]

            inference: Inference = {
                "premises": premises,
                "claim": claim,
                "scheme": (
                    "Default Inference"
                    if node["text"] == "Practical reasoning"  # A category, not scheme
                    or node["text"] not in scheme_to_category
                    else node["text"]
                ),
                "category": scheme_to_category.get(node["text"], "Default Category"),
                "timestamp": claim_node["timestamp"],
            }
            inferences.append(inference)

    inferences = sorted(inferences, key=lambda x: x["timestamp"])

    with open(file.replace("US2016G1tvWALTON", "US2016G1tvWALTON_Category"), "w") as f:
        json.dump(inferences, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    for file in glob.glob("dataset/US2016G1tvWALTON/*.json"):
        main(file)
