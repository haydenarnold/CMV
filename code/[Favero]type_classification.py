import pandas as pd
import os
from openai import OpenAI
from dotenv import load_dotenv
import json

# 1. Load the dataset
df = pd.read_csv('type_cls_data.csv')

# 2. Few-shot Examples
essay_example = []
for idx in ['007ACE74B050', 'B2C131C2B3AB', '016F1BA050BB']:
    essay = ""
    for i, row in df[df['essay_id'] == idx].iterrows():
        essay += row['discourse_text'] + '<SEP>'
    essay_example.append(essay)

example = f"""
[Example 1]
'Essay Context': {essay_example[0]},
 'Argument to classify': "On my perspective, I think that the face is a natural landform because I dont think that there is any life on Mars. In these next few paragraphs, I'll be talking about how I think that is is a natural landform "
 'Type': 'Position'

[Example 2]
 'Essay Context': {essay_example[1]}
 'Argument to classify': "and there are reasons of having the electoral congress, if you are part of the united states you can give your opinion and vote for the person that you think is going to the right one." 
 'Type': 'Evidence'

[Example 3]
 'Essay Context': {essay_example[2]}
 'Argument to classify': "Driverless cars could be more dangerous than the dangers we have now, revolving around the cars, traffic, and raidlroads all around us "
 'Type': 'Claim'
"""

# 3. Few-shot Prompting
# OpenAI API Key Setup
# load .env file
load_dotenv()
OpenAI.api_key = os.getenv('OPENAI_API_KEY')

# OpenAI API 연결 (환경변수로 API Key 설정했어야 함)
client = OpenAI()

def few_shot_prompt_type_classification(essay, argument, example):
    """
    에세이 전체(essay_text)와 현재 분류할 논증(argument_text)을 입력으로 받아
    few-shot prompting을 통해 type classification을 수행하는 함수
    """
    
    # prompt
    prompt = (
        f"""
       #Task: You are a very strict AI evaluator specializing in detecting the type of argument in essays. Given the essay context, classify the type of the argument. Answer with exactly one of the possible types presented below.
    
       #Possible Types: 
       - <Lead>: An introduction that begins with a statistic, quotation, description, or other device to grab the reader’s attention and point toward the thesis. 
       - <Position>: An opinion or conclusion on the main question. 
       - <Claim>: A statement that supports the position.
       - <Counterclaim>: A statement that opposes another claim or provides an opposing reason to the position. 
       - <Rebuttal>: A statement that refutes a counterclaim. 
       - <Evidence>: Ideas or examples that support claims, counterclaims, or rebuttals. 
       - <Concluding Statement>: A statement that restates the claims and summarizes the argument. 
       
       #Few-shot example 
       {example}
       
       #User Input:
       Essay Context: {essay} 
       Argument to classify: {argument}
       #Output Format:
       [TYPE]
       
       (Replace [TYPE] with exactly one type from the list. Do not add extra explanation.)"""
    )
    
    # LLM 호출
    response = client.chat.completions.create(
        model="gpt-4o-mini",  
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.0  
    )
    
    predicted_type = response.choices[0].message.content.strip()
    return predicted_type

type_prediction = []
for idx, row in df.iterrows():
    essay = row['original_text']
    cache = []
    for arg in row['discourse_text']:
        predicted_type = few_shot_prompt_type_classification(essay=essay, argument=arg, example=example)
        cache.append(predicted_type)
    type_prediction.append(
        {'essay_id': row['essay_id'], 'predicted_type': cache}
    )
    if (idx + 1) % 10 == 0:
        with open('type_prediction.json', 'w', encoding='utf-8') as f:
            json.dump(type_prediction, f, ensure_ascii=False, indent=2)
        print(f"[💾] Progress saved at {idx + 1}/{len(df)} files")


with open('type_prediction.json', 'w', encoding='utf-8') as f:
    json.dump(type_prediction, f, ensure_ascii=False, indent=2)
print(f"[💾] All files saved")