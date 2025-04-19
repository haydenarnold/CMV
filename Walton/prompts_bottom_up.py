from typing import Literal

from prompts_scheme import Scheme, compendiums, Compendiums

# Walton, Douglas. 2012. “Using Argumentation Schemes for Argument Extraction: A Bottom-Up Method.” International Journal of Cognitive Informatics and Natural Intelligence (IJCINI) 6 (3): 33–61.
identification_conditions: Compendiums = {
    "Argument from consequences": """
        Identification Conditions:
            (1) A decision about an action, or a proposal for action, is being considered, and
            (2) pro and con arguments need to be weighed.
    """,
    "Practical reasoning": """
        Identification Conditions:
            (1) A decision about an action, or a proposal for action, is being considered,
            (2) pro and con arguments need to be weighed, and
            (3) an agent is advocating going ahead to carry out a particular action, or policy for action, based on a goal that has been expressed by the agent, or can be attributed to the agent.
    """,
    "Argument from sign": """
        Identification Conditions:
            (1) There is a commonly known sequence of pairs of events such that one can normally be expected to happen after another, or 
            (2) there is a best explanation from a given set of facts which forms the basis of the conjecture that this explanation can be drawn as a conclusion on the basis of an intelligent guess. 
            An example of (1) would be the argument that dark clouds are a sign of rain. 
            An example of (2) would be argument Jane has recently found that she has red spots on her skin, therefore Jane has the measles.
    """,
    "Argument from verbal classification": """
        Identification Conditions:
            (1) An attempt is being made to classify some particular object under an existing verbal classification, and
            (2) there will be logical consequences drawn from the classification once it has been made.
            For example, if something has property of bringing in oxygen by gills it can be classified as a fish.
            This object has the property of bringing in oxygen by gills. So, this object is a fish [find better example if possible].
    """,
}


def system_prompt_bottom_up(speaker: str, scheme: Scheme):
    return f"""
        You are an expert in argumentation analysis.
        You will be given a debate script that includes multiple participants.
        Your task is determining whether {speaker} adopts '{scheme}' in the dialog.
        You can judge {speaker} adopts a '{scheme}' when some of the premise and claim pairs that make up the argument satisfy the following structure and identification conditions:
        -----

        {compendiums[scheme]}
        {identification_conditions.get(scheme, "")}

        -----
        If {speaker} adopts '{scheme}' in the given conversation, please answer with 'True.' Otherwise, answer with 'False.'
        If true, specify a pair of premise and claim that corresponds to the '{scheme}'.
        Respond with a JSON object in this format:
        {{
            answer: boolean,
            premise: string,
            claim: string,
        }}
    """


if __name__ == "__main__":
    prompt = system_prompt_bottom_up("TRUMP", "Argument from consequences")
    print(prompt)
