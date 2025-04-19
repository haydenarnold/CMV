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


T = TypeVar("T", Node, Edge)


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
                "scheme": node["text"],
                "timestamp": claim_node["timestamp"],
            }
            inferences.append(inference)

    inferences = sorted(inferences, key=lambda x: x["timestamp"])

    with open(file.replace("US2016G1tvWALTON", "US2016G1tvWALTON_Inference"), "w") as f:
        json.dump(inferences, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    for file in glob.glob("dataset/US2016G1tvWALTON/*.json"):
        main(file)
