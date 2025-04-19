from typing import Literal, TypedDict, Tuple, Required
from scheme_full import SchemeFull

# fmt: off
type Step = Literal["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32", "33", "34", "35", "36", "37", "38", "39", "40", "41", "42", "43", "44", "45", "46", "47", "48", "49", "50", "51", "52", "53", "54", "55", "56", "57", "58", "59", "60"]
# fmt: on


class DecisionStepDetail(TypedDict):
    prompts: Tuple[str, str]
    nexts: Tuple[Step | SchemeFull, Step | SchemeFull]


# Visser, Jacky, John Lawrence, Chris Reed, Jean Wagemans, and Douglas Walton. 2020. “Annotating Argument Schemes.” In Argumentation Through Languages and Cultures, edited by Christian Plantin, 101–39. Cham: Springer Nature Switzerland. https://doi.org/10.1007/978-3-031-19321-7_6.
decision_tree: dict[Step, DecisionStepDetail] = {
    "1": {
        "prompts": (
            "Argument relies on a source's opinion or character",
            "Argument does not depend on a source's opinion or character",
        ),
        "nexts": ("2", "17"),
    },
    "2": {
        "prompts": (
            "Argument is about the source's character",
            "Argument is about the source's opinion",
        ),
        "nexts": ("3", "9"),
    },
    "3": {
        "prompts": (
            "Argument establishes the source's character",
            "Argument refers to the source's existing character",
        ),
        "nexts": ("Argumentation from interaction of act and person", "4"),
    },
    "4": {
        "prompts": (
            "Argument relies on the source's good character",
            "Argument relies on bad character",
        ),
        "nexts": ("Ethotic argument", "5"),
    },
    "5": {
        "prompts": (
            "Source is biased",
            "Argument is not related to bias",
        ),
        "nexts": ("6", "7"),
    },
    "6": {
        "prompts": (
            "Source does not take both sides into account",
            "Source's opinion is not acceptable",
        ),
        "nexts": ("Argument from bias", "Bias ad hominem"),
    },
    "7": {
        "prompts": (
            "Source is of bad overall character",
            "The source's actions are not compatible with their commitments",
        ),
        "nexts": ("Generic ad hominem", "8"),
    },
    "8": {
        "prompts": (
            "Source's actions contradict the advocated position",
            "Source is not credible due to inconsistent commitments",
        ),
        "nexts": ("Pragmatic inconsistency", "Circumstantial ad hominem"),
    },
    "9": {
        "prompts": (
            "Argument establishes a source's opinion",
            "Argument is based on an existing opinion",
        ),
        "nexts": ("10", "11"),
    },
    "10": {
        "prompts": (
            "Commitment at issue is consistent with existing commitments",
            "Commitment at issue is not consistent with existing commitments",
        ),
        "nexts": ("Argument from commitment", "Argument from inconsistent commitment"),
    },
    "11": {
        "prompts": (
            "Source is a general group of people",
            "Source is a specific individual",
        ),
        "nexts": ("Argument from popular opinion", "12"),
    },
    "12": {
        "prompts": (
            "Source is an expert in the subject domain",
            "Source's credibility is not based on domain knowledge",
        ),
        "nexts": ("Argument from expert opinion", "13"),
    },
    "13": {
        "prompts": (
            "Source is a witness",
            "Source is not a witness",
        ),
        "nexts": ("Argument from witness testimony", "14"),
    },
    "14": {
        "prompts": (
            "Argument is based on the source's memories",
            "Argument does not explicitly refer to memories",
        ),
        "nexts": ("Argument from memory", "15"),
    },
    "15": {
        "prompts": (
            "Argument is based on the source's visual perception",
            "Argument does not explicitly refer to perception",
        ),
        "nexts": ("Argument from perception", "16"),
    },
    "16": {
        "prompts": (
            "Conclusion is about a course of action",
            "Argument is not action-oriented",
        ),
        "nexts": ("Two-person practical reasoning", "Argument from position to know"),
    },
    "17": {
        "prompts": (
            "Conclusion is about a course of action",
            "Conclusion is not specifically action-oriented",
        ),
        "nexts": ("18", "32"),
    },
    "18": {
        "prompts": (
            "Argument focuses on the outcome of an action",
            "Argument hinges on another motivation for the action",
        ),
        "nexts": ("22", "19"),
    },
    "19": {
        "prompts": (
            "Course of action follows an established practice",
            "Course of action is compared to a similar or alternative action",
        ),
        "nexts": ("20", "21"),
    },
    "20": {
        "prompts": (
            "Course of action is explicitly regulated",
            "Course of action follows general practices",
        ),
        "nexts": ("Argument from rules", "Argument from popular practice"),
    },
    "21": {
        "prompts": (
            "Action is best alternative on the basis of prior commitments",
            "Action is directly compared to another",
        ),
        "nexts": ("Argument from sunk costs", "Practical reasoning from analogy"),
    },
    "22": {
        "prompts": (
            "Conclusion promotes a positive outcome",
            "Conclusion prevents a negative outcome",
        ),
        "nexts": ("23", "26"),
    },
    "23": {
        "prompts": (
            "Course of action assists someone else",
            "Course of action does not offer help",
        ),
        "nexts": ("24", "25"),
    },
    "24": {
        "prompts": (
            "Course of action relieves suffering",
            "Argument does not mention suffering",
        ),
        "nexts": ("Argument from distress", "Argument from need for help"),
    },
    "25": {
        "prompts": (
            "Course of action promotes a goal",
            "Course of action is not related to an explicit goal",
        ),
        "nexts": ("Argument from consequences", "Practical reasoning"),
    },
    "26": {
        "prompts": (
            "Conclusion is in favour of a course of action",
            "Conclusion is against a course of action",
        ),
        "nexts": ("27", "29"),
    },
    "27": {
        "prompts": (
            "Course of action is already ongoing",
            "Action is still to commence",
        ),
        "nexts": ("Argument from waste", "28"),
    },
    "28": {
        "prompts": (
            "Action is motivated by fear",
            "Argument is not about a fearful situation",
        ),
        "nexts": ("Argument from fear appeal", "Pragmatic argument from alternatives"),
    },
    "29": {
        "prompts": (
            "Chain of events would lead to bad outcome",
            "Action's direct outcome is bad",
        ),
        "nexts": ("Slippery slope argument", "30"),
    },
    "30": {
        "prompts": (
            "Performing action would lead to punishment",
            "Argument is not related to specific threat",
        ),
        "nexts": ("Argument from threat", "31"),
    },
    "31": {
        "prompts": (
            "Action would lead to dangerous situation",
            "Action would lead to other bad consequences",
        ),
        "nexts": (
            "Argument from danger appeal",
            "Argument from consequences",
        ),
    },
    "32": {
        "prompts": (
            "Argument explicitly mentions values",
            "Argument is not specifically value-based",
        ),
        "nexts": ("33", "34"),
    },
    "33": {
        "prompts": (
            "Conclusion is about retaining a goal",
            "Conclusion is about valuation",
        ),
        "nexts": ("Argument from values", "Argument from sacrifice"),
    },
    "34": {
        "prompts": (
            "Argument is about classification or legal rules",
            "Argument is not about classification or legal rules",
        ),
        "nexts": ("35", "45"),
    },
    "35": {
        "prompts": (
            "Conclusion is about the applicability of a legal rule",
            "Argument is about meaning or classification",
        ),
        "nexts": ("36", "39"),
    },
    "36": {
        "prompts": (
            "Chain of similar cases supports application of rule",
            "Rule does not apply in this case",
        ),
        "nexts": ("Precedent slippery slope argument", "37"),
    },
    "37": {
        "prompts": (
            "Rule does not apply due to special circumstances",
            "Argument is about an exception to the rule",
        ),
        "nexts": ("Argument from plea for excuse", "38"),
    },
    "38": {
        "prompts": (
            "Premise refers to a recognised type of exception",
            "Conclusion establishes a new exception to the rule",
        ),
        "nexts": ("Argument for an exceptional case", "Argument from precedent"),
    },
    "39": {
        "prompts": (
            "Argument is based on an existing meaning or classification",
            "Argument establishes a new meaning or classification",
        ),
        "nexts": ("40", "41"),
    },
    "40": {
        "prompts": (
            "Argument uses a term with arbitrary meaning",
            "Argument uses a term with vague meaning",
        ),
        "nexts": (
            "Argument from arbitrariness of a verbal classification",
            "Argument from vagueness of verbal classification",
        ),
    },
    "41": {
        "prompts": (
            "Argument relies on a chain of reasoning",
            "Argument constitutes a single reasoning step",
        ),
        "nexts": ("42", "43"),
    },
    "42": {
        "prompts": (
            "Conclusion establishes a new classification",
            "Conclusion rejects a new classification",
        ),
        "nexts": ("Sorites slippery slope argument", "Verbal slippery slope argument"),
    },
    "43": {
        "prompts": (
            "Conclusion establishes a new meaning",
            "Conclusion establishes a new classification",
        ),
        "nexts": ("Argument for constitutive-rule claims", "44"),
    },
    "44": {
        "prompts": (
            "New classification is based on a definition",
            "New classification is based on a property",
        ),
        "nexts": (
            "Argument from definition to verbal classification",
            "Argument from verbal classification",
        ),
    },
    "45": {
        "prompts": (
            "Argument relies on a chain of reasoning",
            "Argument constitutes a single reasoning step",
        ),
        "nexts": ("46", "47"),
    },
    "46": {
        "prompts": (
            "Conclusion is about accepting something",
            "Conclusion is about rejecting something",
        ),
        "nexts": ("Argument from gradualism", "Pull slippery slope argument"),
    },
    "47": {
        "prompts": (
            "Argument relies on a causal relation",
            "Argument does not specifically rely on causality",
        ),
        "nexts": ("48", "49"),
    },
    "48": {
        "prompts": (
            "Argument relies on a known causal relation",
            "Argument establishes a new causal relation",
        ),
        "nexts": (
            "Argument from cause to effect",
            "Argument from correlation to cause",
        ),
    },
    "49": {
        "prompts": (
            "Argument relies on an individual case",
            "Argument relates to (a collection of) other cases",
        ),
        "nexts": ("54", "50"),
    },
    "50": {
        "prompts": (
            "Conclusion attributes a property",
            "Conclusion rejects a property",
        ),
        "nexts": ("51", "53"),
    },
    "51": {
        "prompts": (
            "Argument is based on group membership",
            "Argument is based on a part-whole relation",
        ),
        "nexts": ("Argumentation from the group and its members", "52"),
    },
    "52": {
        "prompts": (
            "Reasoning goes from the parts to the whole",
            "Reasoning goes from the whole to its parts",
        ),
        "nexts": ("Argument from composition", "Argument from division"),
    },
    "53": {
        "prompts": (
            "Argument is based on contradictory properties",
            "Subject is not an element of the expected class",
        ),
        "nexts": ("Argument from oppositions", "Epistemic argument from ignorance"),
    },
    "54": {
        "prompts": (
            "Argument refers to a characteristic sign",
            "Argument is based on a comparison",
        ),
        "nexts": ("55", "57"),
    },
    "55": {
        "prompts": (
            "Characteristic sign is absent",
            "Characteristic sign is present",
        ),
        "nexts": ("Argument from ignorance", "56"),
    },
    "56": {
        "prompts": (
            "Conclusion is a hypothesis",
            "Premise mentions a sign",
        ),
        "nexts": ("Argument from evidence to a hypothesis", "Argument from sign"),
    },
    "57": {
        "prompts": (
            "Case at issue is similar to compared case(s)",
            "Case at issue is different from compared case(s)",
        ),
        "nexts": ("58", "59"),
    },
    "58": {
        "prompts": (
            "Argument compares between particular instances",
            "Argument generalises from a particular instance",
        ),
        "nexts": ("Argument from analogy", "Argument from example"),
    },
    "59": {
        "prompts": (
            "Explanation is better than the alternatives",
            "Argument compares to an opposite case",
        ),
        "nexts": ("Abductive argumentation scheme", "60"),
    },
    "60": {
        "prompts": (
            "Argument rejects an alternative",
            "Argument based on opposite treatment in a contrary case",
        ),
        "nexts": ("Argument from alternatives", "Rhetorical argument from oppositions"),
    },
}


def system_prompt(step: Step):
    return f"""
        You are an expert in argumentation analysis.
        You will be given a pair of premises and a conclusion that comprises an argument.
        Your task is to determine the most relevant explanation about it.
        Two opposite explanations are:
        -----

        0: {decision_tree[step]['prompts'][0]}
        1: {decision_tree[step]['prompts'][1]}

        -----
        If the first explanation is more relevant, please answer with '0.' Otherwise, answer with '1.'
        Respond with a JSON object in this format:
        {{
            answer: Literal[0, 1], 
        }}
    """


if __name__ == "__main__":
    prompt = system_prompt("4")
    print(prompt)
