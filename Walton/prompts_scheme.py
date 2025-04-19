from typing import Literal
import json

# Top 20 frequently used scheme
# Visser, Jacky, John Lawrence, Chris Reed, Jean Wagemans, and Douglas Walton. 2020. “Annotating Argument Schemes.” In Argumentation Through Languages and Cultures, edited by Christian Plantin, 101–39. Cham: Springer Nature Switzerland.
type Scheme = Literal[
    "Argument from example",
    "Argument from cause to effect",
    "Practical reasoning",  # Here assumes it as category, not scheme
    "Argument from consequences",
    "Argument from sign",
    "Argument from verbal classification",
    "Generic ad hominem",
    "Circumstantial ad hominem",
    "Pragmatic argument from alternatives",
    "Argument from values",
    "Default Inference",
    "Argument from position to know",
    "Argument from fear appeal",  # No super-category
    "Argument from alternatives",
    "Argument from bias",
    "Argument from analogy",
    "Argument from popular opinion",
    "Argument from danger appeal",
    "Argument from popular practice",
    "Argument from composition",  # No super-category
]
type Compendiums = dict[Scheme, str]

schemes: list[Scheme] = [
    "Argument from example",
    "Argument from cause to effect",
    "Practical reasoning",
    "Argument from consequences",
    "Argument from sign",
    "Argument from verbal classification",
    "Generic ad hominem",
    "Circumstantial ad hominem",
    "Pragmatic argument from alternatives",
    "Argument from values",
    "Default Inference",
    "Argument from position to know",
    "Argument from fear appeal",
    "Argument from alternatives",
    "Argument from bias",
    "Argument from analogy",
    "Argument from popular opinion",
    "Argument from danger appeal",
    "Argument from popular practice",
    "Argument from composition",
]

# Walton, Douglas, Christopher Reed, and Fabrizio Macagno. 2008. Argumentation Schemes. Cambridge University Press.
compendiums: Compendiums = {
    "Argument from example": """
        1.
            Premise: In this particular case, the individual a has property F and also property G.
            Conclusion: Therefore, generally, if x has property F, then it also has property G.
        2.
            Premise 1: Usually, if x has property F (belongs to class F), x has property G.
            Premise 2: In this case, k has property F and property G.
            Conclusion: The rule is valid.
        3.
            Premise 1: Individual P is prestigious for (admired by) individuals Qs.
            Premise 2: P carries out acts A.
            Premise 3: If P carries out A, A are worth being imitated by Qs.
            Conclusion: Qs should do A.
        4.
            Premise 1: Individual P is not prestigious for (not admired by) ind individuals Qs. \
            Premise 2: P carries out acts A.
            Premise 3: Qs want to be different from P.
            Conclusion: Qs should not do A.
    """,
    "Argument from cause to effect": """
        1.
            Major Premise: Generally, if A occurs, then B will (might) occur.
            Minor Premise: In this case, A occurs (might occur).
            Conclusion: Therefore, in this case, B will (might) occur.
    """,
    "Practical reasoning": """
        1.
            Major Premise: I have a goal G.
            Minor Premise: Carrying out this action A is a means to realize G.
            Conclusion: Therefore, I ought (practically speaking) to carry out this action A.
        2.
            Goal Premise: My goal is to bring about A.
            Alternatives Premise: I reasonably consider on the given information that bringing about at least one of [B0, B1, ..., Bn] is necessary to bring about A.
            Selection Premise: I have selected one member Bi as an acceptable, or as the most acceptable, necessary (or sufficient) condition for A.
            Practicality Premise: Nothing unchangeable prevents me from bringing about Bi, as far as I know.
            Sick Effects Premise: Bringing about A is more acceptable to me than not bringing about Bi.
            Conclusion: Therefore, it is required that I bring about Bi.
        3.
            Premise 1: I have a goal G.
            Premise 2: G is supported by my set of values, V.
            Premise 3: Bringing about A is necessary (or sufficient) for me to bring about(;.
            Conclusion: Therefore, I should (practically ought to) bring about A.
        4.
            Major Premise: Doing act A contributes to goal G.
            Minor Premise: Person P has goal G.
            Conclusion: Therefore, person P should do act A.
        5.
            Premise 1: x is the means to the end y.
            Premise 2: y is good (bad).
            Conclusion: x is good/less bad (bad).
        6.
            Premist 1: Means x should be regarded as an end (end x should be regarded as a means).
            Premise 2: Ends are more important than the means used to achieve them.
            Conclusion: x should (should not) be regarded as highly important.
        7.
            Premise 1: x is the means to the end y.
            Premise 2: x is easy (not easy) to achieve.
            Conclusion: y is good (bad).
    """,
    "Argument from consequences": """
        1.
            Premise: If A is brought about, good consequences will plausibly occur.
            Conclusion: Therefore, A should be brought about.
        2.
            Premise: If A is brought about, then bad consequences will occur.
            Conclusion: Therefore, A should not be brought about.
        3.
            Premise 1: If I (an agent) bring about (don't bring about) A, then B will occur.
            Premise 2: B is a bad outcome (from the point ohiew of my goals).
            Conclusion: Therefore, I should not (practically speaking) bring about A.
        4.
            Premise 1: You were considering not doing A.
            Premise 2: But, if youdo not do A, some consequence 8, which will be very bad for you, will occur, or is likely to occur.
            Conclusion: Therefore, you ought to reconsider and (other things being equal) you ought (prudentially) to do A.
    """,
    "Argument from sign": """
        1.
            Specific Premise: A (a finding) is true in this situation.
            General Premise: B is generally indicated as true when its sign, A, is true.
            Conclusion: B is true in this situation.
    """,
    "Argument from verbal classification": """
        1.
            Individual Premise: A has property F.
            Classification Premise: For all x, if x has property F; then x can be classified as having property G.
            Conclusion: A has property G.
    """,
    "Generic ad hominem": """
        1.
            Character Attack Premise: A is a person of bad character.
            Conclusion: A's argument alpha should not be accepted.
    """,
    "Circumstantial ad hominem": """
        1.
            Argument Premise: X advocates argument a, which has proposition A as its conclusion. 
            Inconsistent Commitment Premise: X is personally committed to the opposite (negation) of A, as shown by commitments expressed in her/his personal actions or personal circumstances expressing such commitments. 
            Credibility Questioning Premise: X's credibility as a sincere person who believes in his own argument has been put into question (by the two premises above). 
            Conclusion: The plausibility of X's argument a is decreased or destroyed.
    """,
    "Pragmatic argument from alternatives": """
        1. 
            Premise r: Either you (the respondent) must bring about A, or B will occur. 
            Premise 2: B is bad or undesirable, from your point of view. 
            Conclusion: Therefore, you should (ought to, practically speaking) bring about A.
    """,
    "Argument from values": """
        1.
            Premise 1: Value V is positive as judged by agent A (judgment value). 
            Premise 2: The fact that value V is positive affects the interpretation and therefore the evaluation of goal G of agent A (if value V is good, it supports commitment to goal G). 
            Conclusion: V is a reason for retaining commitment to goal G.
        2.
            Premise 1: Value V is negative as judged by agent A (judgment value). 
            Premise 2: The fact that value V is negative affects the interpretation and therefore the evaluation of goal G of agent A (if value V is bad, it goes against commitment to goal G). 
            Conclusion: V is a reason for retracting commitment to goal G.
    """,
    "Argument from position to know": """
        1.
            Major Premise: Source a is in position to know about things in a certain subject domain S containing proposition A. 
            Minor Premise: a asserts that A is true (false). 
            Conclusion: A is true (false).
    """,
    "Argument from fear appeal": """
        1.
            Premise 1: If you do not bring about A, then D will occur. 
            Premise 2: D is very bad for you.
            Premise 3: Therefore, you ought to prevent D if possible. 
            Premise 4: But the only way for you to prevent D is bring about A. 
            Conclusion: Therefore, you ought to bring about A.
    """,
    "Argument from alternatives": """
        1.
            Major Premise: Either X or Y can be the case. 
            Minor Premise: X is plausibly not the case. 
            Conclusion: Y is plausibly the case.
        2.
            Major Premise: Either X or Y can be required. 
            Minor Premise: X is required. 
            Conclusion: Y is not required.
    """,
    "Argument from bias": """
        1.
            Major Premise: If x is biased, then x is less likely to have taken the evidence on both sides into account in arriving at conclusion A. 
            Minur Premise: Arguer a is biased. 
            Conclusion: Arguer a is less likely to have taken the evidence on both sides into account in arriving at conclusion A.
    """,
    "Argument from analogy": """
        1.
            Similarity Premise: Generally, case C1 is similar to case C2. 
            Base Premise: A is true (false) in case C1. 
            Conclusion: A is true (false) in case C2.
    """,
    "Argument from popular opinion": """
        1.
            General Acceptance Premise: A is generally accepted as tme. 
            Presumption Premise: If A is generally accepted as true, that gives a reason in favor of A. 
            Conclusion: There is a reason in favor of A.
    """,
    "Argument from danger appeal": """
        1.
            Premise I: If you (the respondent) bring about A. then B will occur. 
            Premise 2: B is a danger to you. 
            Conclusion: Therefore (on balance) you should not bring about A.
    """,
    "Argument from popular practice": """
        1.
            Major Premise: A is a popular practice among those who are familiar with what is acceptable or not in regard to A. 
            Minor Premise: If A is a popular practice among those familiar with what is acceptable or not with regard to A, that gives a reason to think that A is acceptable. 
            Conclusion: Therefore, A is acceptable in this case.
    """,
    "Argument from composition": """
        1.
            Premise: All the parts of X have property Y. 
            Conclusion: Therefore, X has property Y.
        2.
            Premise 1: y is a species (part) of X. 
            Premise 2: X is A. 
            Conclusion: y is A (is less A than X, because it is a part of it; it is less A than X because it is a smaller part of it).
    """,
    "Default Inference": """
        None of the schemes above apply.
    """,
}


def system_prompt_inference(selected_schemes: list[Scheme] = schemes):
    selected_compendiums = {key: compendiums[key] for key in selected_schemes}

    return f"""
        You are an expert in argumentation analysis.
        You will be given a set of premises and a conclusion.
        Your task is to classify the set of premises and conclusion with the argumentation schemes.
        You can judge whether the argumentation scheme has been adopted by following definitions:
        -----

        {json.dumps(selected_compendiums, indent=4).replace("\\n", "\n")}

        ----- 
        The order of premises is arbitrary and irrelevant to the premise indexes in the definitions.
        Your answer should be one of {selected_schemes}
        Respond with a JSON object in this format:
        {{
            answer: str, 
        }}
    """


if __name__ == "__main__":
    prompt = system_prompt_inference()
    print(prompt)
