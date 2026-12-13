import streamlit as st
import torch
import json
import re
import numpy as np
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
import os

if "Messages" not in st.session_state:
    st.session_state.Messages = []

DatasetPath = r"D:\Main\Codeing\Python-Tut\NeuralDreamers\01-ChatBot-Shahriar\ChatBot-Shahriar\Data\CleanedJson\S1-Q&A.json"
ModelPath = r"D:\Enigma\Projects\Shahriyar\Main\Model\pars_Bert\Pars"
Device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EmbeddingFilePath = r"D:\Enigma\Projects\Shahriyar\Main\Model\pars_Bert\question_embeddings.npy"
Tokenizer = AutoTokenizer.from_pretrained(ModelPath)
Model = AutoModel.from_pretrained(ModelPath)
Model.to(Device)
Model.eval()

SimilarityThreshold = 0.65
TopNCandidates = 5

def GetEmbeddings(Texts):
    Inputs = Tokenizer(Texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(Device)
    with torch.no_grad():
        Outputs = Model(**Inputs)
    return Outputs.last_hidden_state[:, 0, :].cpu().numpy()

def GetEmbedding(Text):
    return GetEmbeddings([Text])[0]

def LoadDataset():
    with open(DatasetPath, "r", encoding="utf-8") as f:
        Data = json.load(f)
    return Data["Questions"]

def ExtractKeywords(Text):
    Words = re.findall(r'\w+', Text.lower())
    return Counter([w for w in Words if len(w) > 2 and w not in ["است", "برای", "که", "این", "با", "از", "به", "در", "و"]])

def ComputeContextScore(UserQuestion, CandidateQuestion):
    UserKeywords = ExtractKeywords(UserQuestion)
    CandKeywords = ExtractKeywords(CandidateQuestion)
    return sum((UserKeywords & CandKeywords).values())

def SaveDatasetEmbeddings(Dataset, Filename=EmbeddingFilePath):
    Questions = [Item["Question"] for Item in Dataset]
    np.save(Filename, GetEmbeddings(Questions))

def LoadDatasetEmbeddings(Filename=EmbeddingFilePath):
    return np.load(Filename)

def FindBestAnswer(UserQuestion, UserEmb, Dataset, DatasetEmbeddings):
    Similarities = []
    for Emb, Item in zip(DatasetEmbeddings, Dataset):
        Sim = cosine_similarity(UserEmb.reshape(1, -1), Emb.reshape(1, -1))[0][0]
        Similarities.append((Sim, Item))

    Similarities.sort(reverse=True, key=lambda x: x[0])
    TopCandidates = Similarities[:TopNCandidates]

    BestScore = -1
    BestAnswer = None
    BestSimilarity = 0

    for Sim, Item in TopCandidates:
        ContextScore = ComputeContextScore(UserQuestion, Item["Question"])
        TotalScore = Sim + (ContextScore * 0.05)

        if TotalScore > BestScore:
            BestScore = TotalScore
            BestAnswer = Item["Answer"]
            BestSimilarity = Sim

    return (BestAnswer, BestSimilarity) if BestSimilarity >= SimilarityThreshold else (None, BestSimilarity)

@st.cache_resource
def InitializeChatbot():
    Dataset = LoadDataset()
    if (not os.path.exists(EmbeddingFilePath) or 
        os.path.getsize(EmbeddingFilePath) == 0 or 
        np.load(EmbeddingFilePath).shape[0] != len(Dataset)):
        SaveDatasetEmbeddings(Dataset, EmbeddingFilePath)
    return Dataset, LoadDatasetEmbeddings(EmbeddingFilePath)

Dataset, DatasetEmbeddings = InitializeChatbot()

St.set_page_config(page_icon="✍", page_title="Shahriar - شــــهــــریــــار", layout="wide")
st.title("Shahriar")

for Message in st.session_state.Messages:
    with st.chat_message(Message["Role"]):
        st.markdown(Message["Content"])

if UserInput := st.chat_input("Type Your Message..."):
    st.session_state.Messages.append({"Role": "User", "Content": UserInput})
    with st.chat_message("User"):
        st.markdown(UserInput)
    
    UserEmb = GetEmbedding(UserInput)
    Answer, Similarity = FindBestAnswer(UserInput, UserEmb, Dataset, DatasetEmbeddings)
    
    Response = f"{Answer} (Similarity: {Similarity:.2f})" if Answer else "Sorry I Could Not Find An Answer"
    
    with st.chat_message("Assistant"):
        st.markdown(Response)
    st.session_state.Messages.append({"Role": "Assistant", "Content": Response})

# Run With The "streamlit run Chatbot.py" In The Same Dir !