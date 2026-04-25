import requests
import os
import json
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib


def create_embeddings(text_list):
    r = requests.post("http://localhost:11434/api/embed", json = {"model" : "bge-m3", "input" : text_list})
    
    embedding = r.json()['embeddings']
    return embedding

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json = {"model" : "llama3.2", "prompt" : prompt, "stream" : False})
    response = r.json()
    print(response)
    return response 


jsons = os.listdir("jsons")   #List all the jsons
my_dicts = []
chunk_id = 0
for json_file in jsons:
    with open(f"jsons/{json_file}") as f:
        content = json.load(f)
    embeddings = create_embeddings([c['text'] for c in content['chunks']])
    for i,  chunk in enumerate(content['chunks']):
        #print(chunk)
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id = chunk_id + 1
        my_dicts.append(chunk)

#print(my_dicts)

df = pd.DataFrame.from_records(my_dicts)
#print(df)



incoming_query = input("Ask A Question: ")
question_embedding = create_embeddings([incoming_query])[0]
#print(question_embedding)


#Find similarities with question embeddings with other embeddings
similarites = cosine_similarity(np.vstack(df['embedding'].values), [question_embedding]).flatten()
#print(similarites)
top_results = 5
max_indx = similarites.argsort()[::-1][0:top_results] 
#print(max_indx)

new_df = df.loc[max_indx]
#print(new_df)

prompt = f'''Here are video subtitle chunks containing video number, start time in seconds, end time 
in seconds, the text at that time:
{new_df[["number", "start", "end", "text"]].to_json(orient = "records")}
---------------------------------------------------------------------------------------------------------
"{incoming_query}"
User asked this question related to the video chunks, you have to answere in a human 
way (dont mention the above format, its just for you) where and how much content is told in which video 
(in which video and in which timestamp) and guide the user to go to that particular video, if the 
user ask unrelevant questions, tell him/her that you canonly answere relevent question
'''

with open("prompt.txt", "w") as f:
    f.write(prompt)

response = inference(prompt)["response"]
print(response)

with open("response.txt", "w") as f:
    f.write(response)
# for index, item in new_df.iterrows():
#     print(index, item["title"], item["number"], item["text"], item["start"], item["end"])