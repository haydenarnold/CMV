import json
import glob
from typing import TypedDict, Literal, TypeVar
from collections import defaultdict


class Node(TypedDict):
    text: str
    type: Literal["L", "I", "RA", "CA", "MA", "TA", "YA"]
    nodeID: str
    scheme: str


class Edge(TypedDict):
    fromID: str
    toID: str


class DialogSpeaker(TypedDict):
    dialogs: list[str]
    schemes: dict[str, list[str]]


T = TypeVar("T", Node, Edge)


def findItem(items: list[T], key: str, value: str) -> T | None:
    for item in items:
        if item.get(key) == value:
            return item
    return None


def findSchemesFromLocution(
    nodes: list[Node], edges: list[Edge], nodeID: str
) -> list[str]:
    # Locution -> YA -> Proposition -> RA (Inference)
    ya = None
    for edge in edges:
        if edge["fromID"] == nodeID:
            ya = findItem(nodes, "nodeID", edge["toID"])
            if ya and ya["type"] == "YA":
                break
    if not ya:
        return []
    proposition = None
    for edge in edges:
        if edge["fromID"] == ya["nodeID"]:
            proposition = findItem(nodes, "nodeID", edge["toID"])
            if proposition and proposition["type"] == "I":
                break
    if not proposition:
        return []
    schemes = []
    for edge in edges:
        if edge["fromID"] == proposition["nodeID"]:
            ra = findItem(nodes, "nodeID", edge["toID"])
            if ra and ra["type"] == "RA":
                schemes.append(ra["text"])
    return schemes


def main(file: str):
    with open(file, "r") as f:
        data = json.load(f)
        nodes: list[Node] = data["nodes"]
        edges: list[Edge] = data["edges"]

        dialog = ""
        speaker = ""
        dialogs = []
        schemes = defaultdict(list)
        for node in nodes:
            if node["type"] != "L" or node["text"].count(":") != 1:
                continue
            who, text = [t.strip() for t in node["text"].split(":")]
            if not text:
                continue
            text = text[0].upper() + text[1:]
            if speaker != who:
                speaker = who
                if dialog:
                    dialogs.append(dialog)
                dialog = f"{who} : {text}. "
                schemes[who] += findSchemesFromLocution(nodes, edges, node["nodeID"])
            else:
                dialog += f"{text}. "
                schemes[who] += findSchemesFromLocution(nodes, edges, node["nodeID"])

        if dialog:
            dialogs.append(dialog)

        for key in schemes:
            schemes[key] = list(set(schemes[key]))

        dialogSpeaker = DialogSpeaker(dialogs=dialogs, schemes=schemes)

    with open(file.replace("US2016G1tvWALTON", "US2016G1tvWALTON_Dialog"), "w") as f:
        json.dump(dialogSpeaker, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    for file in glob.glob("dataset/US2016G1tvWALTON/*.json"):
        main(file)
