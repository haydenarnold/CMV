from typing import Literal, TypedDict, Any
from pydantic import BaseModel
import json

from prompts_scheme import Scheme, compendiums

type Category = Literal[
    "Discovery arguments",
    "Practical reasoning",
    "Source-based arguments",
    "Arguments applying rules to case",
    "Default Category",
]


class DiscoveryOutputModel(BaseModel):
    answer: Literal[
        "Argument from sign",
        "Default Inference",
    ]


class PracticalReasoningOutputModel(BaseModel):
    answer: Literal[
        "Argument from consequences",
        "Argument from values",
        "Pragmatic argument from alternatives",
        "Argument from alternatives",
        "Argument from danger appeal",
        "Default Inference",
    ]


class RulesToCaseOutputModel(BaseModel):
    answer: Literal[
        "Argument from example",
        "Argument from cause to effect",
        "Argument from verbal classification",
        "Argument from analogy",
        "Default Inference",
    ]


class SourceBasedOutputModel(BaseModel):
    answer: Literal[
        "Generic ad hominem",
        "Circumstantial ad hominem",
        "Argument from position to know",
        "Argument from bias",
        "Argument from popular opinion",
        "Argument from popular practice",
        "Default Inference",
    ]


class CategoryDetail(TypedDict):
    prompt: str
    schemes: list[Scheme]
    output_model: type[BaseModel]
    examples: list[Any]


# Walton, Douglas, and Fabrizio Macagno. 2015. “A Classification System for Argumentation Schemes.” Argument & Computation 6 (3): 219–45.
categories: dict[Category, CategoryDetail] = {
    "Discovery arguments": {
        "prompt": "An argument constructs a chaining of inferences, such that the conclusion of one local inference becomes a premise of the next one. It aims to establish rules or entities that do not instantiate a rule, but rather create a new one or establish the existence of an entity or property not already included in the rule.",
        "schemes": [
            "Argument from sign",
            "Default Inference",
        ],
        "output_model": DiscoveryOutputModel,
        "examples": [
            {
                "premises": [
                    "these people that we were going to deport for good reason ended up becoming citizens"
                ],
                "claim": "perhaps it was corruption",
            },
            {
                "premises": [
                    "TRUMP calls himself the King of Debt",
                    "TRUMP even at one time suggested that he would try to negotiate down the national debt of the United States",
                ],
                "claim": "CLINTON can only say that she's certainly relieved that her late father never did business with TRUMP",
            },
        ],
    },
    "Practical reasoning": {
        "prompt": "An argument constructs a chaining of inferences, such that the conclusion of one local inference becomes a premise of the next one. Its conclusion is action-oriented (or an assessment on the desirability of an action) and it is based on considerations bound to values and evaluations of future actions.",
        "schemes": [
            "Argument from consequences",
            "Argument from values",
            "Pragmatic argument from alternatives",
            "Argument from alternatives",
            "Argument from danger appeal",
            "Default Inference",
        ],
        "output_model": PracticalReasoningOutputModel,
        "examples": [
            {
                "premises": [
                    "it would be the most extreme version, the biggest tax cuts for the top percent of the people in this country than we 've ever had"
                ],
                "claim": "the kind of plan that TRUMP has put forth would be trickle-down economics all over again",
            },
            {
                "premises": ["We also have to make the economy fairer"],
                "claim": "That starts with raising the national minimum wage and also guarantee , finally , equal pay for women 's work",
            },
        ],
    },
    "Arguments applying rules to case": {
        "prompt": "An argument relates to a situation in which some sort of general rule is applied to the specifics of a given case, and the argument is decided based on how well the rule fits the case.",
        "schemes": [
            "Argument from example",
            "Argument from cause to effect",
            "Argument from verbal classification",
            "Argument from analogy",
            "Default Inference",
        ],
        "output_model": RulesToCaseOutputModel,
        "examples": [
            {
                "premises": [
                    "They're going to Mexico",
                    "They're going to many other countries",
                ],
                "claim": "Our jobs are fleeing the country",
            },
            {
                "premises": ["the other day USA were deporting 800 people"],
                "claim": "people are pouring into the USA",
            },
        ],
    },
    "Source-based arguments": {
        "prompt": "An argument depends on a source, an agent that is in a position to know something. For example, a witness who is thought to have seen some event or to have special knowledge about it. In this kind of argumentation, evaluating the argument depends on characteristics of the source. For example, the credibility of the source or the expertise of the source.",
        "schemes": [
            "Generic ad hominem",
            "Circumstantial ad hominem",
            "Argument from position to know",
            "Argument from bias",
            "Argument from popular opinion",
            "Argument from popular practice",
            "Default Inference",
        ],
        "output_model": SourceBasedOutputModel,
        "examples": [
            {
                "premises": ["perhaps it was corruption"],
                "claim": "perhaps it was worse than pressing the wrong button",
            },
            {
                "premises": [
                    "CLINTON's heard from so many of you about the difficult choices you face and the stresses that you're under"
                ],
                "claim": "CLINTON wants us to do more to support people who are struggling to balance family and work",
            },
        ],
    },
    "Default Category": {
        "prompt": "None of the category above apply.",
        "schemes": [],
        "output_model": BaseModel,  # Do not use, just for type matching
        "examples": [],
    },
}


def system_prompt_category():
    return f"""
        You are an expert in argumentation analysis.
        You will be given a pair of premises and a conclusion.
        Your task is to classify the pair of premises and conclusion with one of the three argumentation categories.
        You can judge which argumentation category has been adopted by following definitions:
        -----

        "Discovery arguments":
            {categories['Discovery arguments']['prompt']}
            Including sub-categories: {categories['Discovery arguments']['schemes'][:-1]}.
            Examples: {categories['Discovery arguments']['examples']}

        "Practical reasoning":
            {categories['Practical reasoning']['prompt']}
            Including sub-categories: {categories['Practical reasoning']['schemes'][:-1]}.
            Examples: {categories['Practical reasoning']['examples']}

        "Arguments applying rules to case":
            {categories['Arguments applying rules to case']['prompt']}
            Including sub-categories: {categories['Arguments applying rules to case']['schemes'][:-1]}.
            Examples: {categories['Arguments applying rules to case']['examples']}

        "Source-based arguments":
            {categories['Source-based arguments']['prompt']}
            Including sub-categories: {categories['Source-based arguments']['schemes'][:-1]}.
            Examples: {categories['Source-based arguments']['examples']}

        "Default Category":
            {categories['Default Category']['prompt']}

        -----
        Your answer should be one of {categories.keys()}
        Respond with a JSON object in this format:
        {{
            answer: str, 
        }}
    """


# Same conversation version
def system_prompt_category_scheme(category: Category):
    if category == "Default Category":
        raise ValueError("Default Category does not have scheme")

    selected_schemes = categories[category]["schemes"]
    selected_compendiums = {key: compendiums[key] for key in selected_schemes}

    return f"""
        Identify which sub-category (argumentation scheme) is adopted for the pair of premises and conclusion.
        You can judge which scheme has been adopted by following definitions:
        -----

        {json.dumps(selected_compendiums, indent=4).replace("\\n", "\n")}

        -----
        Your answer should be one of {selected_schemes}
        Respond with a JSON object in this format:
        {{
            answer: str, 
        }}
    """


# New conversation version
def system_prompt_category_scheme_new(category: Category):
    if category == "Default Category":
        raise ValueError("Default Category does not have scheme")

    selected_schemes = categories[category]["schemes"]
    selected_compendiums = {key: compendiums[key] for key in selected_schemes}

    return f"""
        You are an expert in argumentation analysis.
        You will be given a pair of premises and a conclusion.
        It is classified as a super-category {category}, which is defined as:
        {categories[category]["prompt"]}
        Your task is to judge which specific argumentation scheme is applied to the pair.
        You can judge by following scheme definitions:
        -----

        {json.dumps(selected_compendiums, indent=4).replace("\\n", "\n")}

        -----
        Your answer should be one of {selected_schemes}
        Respond with a JSON object in this format:
        {{
            answer: str,
        }}
    """


if __name__ == "__main__":
    prompt = system_prompt_category()
    print(prompt)

    # prompt = system_prompt_category_scheme("Practical reasoning")
    # print(prompt)

    # prompt = system_prompt_category_inference("Source-based arguments")
    # print(prompt)

    # prompt = system_prompt_category_inference("Arguments applying rules to case")
    # print(prompt)
