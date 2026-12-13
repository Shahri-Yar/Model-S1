import streamlit as st
import torch
import json
import re
import numpy as np
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
import os

dataset_path = r"D:\Enigma\Projects\Shahriyar\Main\Model\pars_Bert\S1-Q&A.json"
model_path = r"D:\Enigma\Projects\Shahriyar\Main\Model\pars_Bert\Pars"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
embedding_file_path = r"D:\Enigma\Projects\Shahriyar\Main\Model\pars_Bert\question_embeddings.npy"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModel.from_pretrained(model_path)
model.to(device)
model.eval()

similarity_threshold = 0.65
top_n_candidates = 5

def get_embeddings(texts):
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
    return embeddings

def get_embedding(text):
    return get_embeddings([text])[0]

def load_dataset():
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["questions"]

def extract_keywords(text):
    words = re.findall(r'\w+', text.lower())
    keywords = [w for w in words if len(w) > 2 and w not in ["است", "برای", "که", "این", "با", "از", "به", "در", "و"]]
    return Counter(keywords)

def compute_context_score(user_question, candidate_question):
    user_keywords = extract_keywords(user_question)
    cand_keywords = extract_keywords(candidate_question)
    common = sum((user_keywords & cand_keywords).values())
    return common

def save_dataset_embeddings(dataset, filename = embedding_file_path):
    questions = [item["question"] for item in dataset]
    embeddings = get_embeddings(questions)
    np.save(filename, embeddings)
    print(f"Saved embeddings to {filename}")

def find_best_answer(user_question, user_emb, dataset, dataset_embeddings):
    similarities = []
    for emb, item in zip(dataset_embeddings, dataset):
        sim = cosine_similarity(user_emb.reshape(1, -1), emb.reshape(1, -1))[0][0]
        similarities.append((sim, item))

    similarities.sort(reverse=True, key=lambda x: x[0])
    top_candidates = similarities[:top_n_candidates]

    best_score = -1
    best_answer = None
    best_similarity = 0

    for sim, item in top_candidates:
        context_score = compute_context_score(user_question, item["question"])
        total_score = sim + (context_score * 0.05)

        if total_score > best_score:
            best_score = total_score
            best_answer = item["answer"]
            best_similarity = sim

    if best_similarity >= similarity_threshold:
        return best_answer, best_similarity
    else:
        return None, best_similarity

st.set_page_config(page_icon="✍", page_title="Shahriar - شــــهــــریــــار", layout="wide")
st.title("Shahriar")

@st.cache_resource
def InitializeChatbot():
    Dataset = load_dataset()
    
    if not os.path.exists(embedding_file_path) or os.path.getsize(embedding_file_path) == 0:
        save_dataset_embeddings(Dataset, embedding_file_path)
    else:
        loaded_embeddings = np.load(embedding_file_path)
        if loaded_embeddings.ndim == 0 or loaded_embeddings.shape[0] != len(Dataset):
            save_dataset_embeddings(Dataset, embedding_file_path)

    return Dataset, np.load(embedding_file_path)

Dataset, DatasetEmbeddings = InitializeChatbot()

if "Messages" not in st.session_state:
    st.session_state.Messages = []

for Message in st.session_state.Messages:
    with st.chat_message(Message["Role"]):
        st.markdown(Message["Content"])

if UserInput := st.chat_input("Type Your Message..."):
    st.session_state.Messages.append({"Role": "User", "Content": UserInput})
    with st.chat_message("User"):
        st.markdown(UserInput)
    
    UserEmb = get_embedding(UserInput)
    Answer, Similarity = find_best_answer(UserInput, UserEmb, Dataset, DatasetEmbeddings)
    
    Response = f"{Answer} (Similarity: {Similarity:.2f})" if Answer else "متاسفم، جوابی پیدا نکردم."

    with st.chat_message("Assistant"):
        st.markdown(Response)
    st.session_state.Messages.append({"Role": "Assistant", "Content": Response})


# streamlit run Shahriyar.py

# if __name__ == "__main__":
#     chat()


# def chat():
#     embedding_file_path = r"D:\Enigma\Projects\Shahriyar\Main\Model\pars_Bert\question_embeddings.npy"
#     dataset = load_dataset()


#     if (not os.path.exists(embedding_file_path) or
#         os.path.getsize(embedding_file_path) == 0 or
#         np.load(embedding_file_path).shape[0] != len(dataset)):
        
#         print("Embedding file is missing or outdated. Recalculating embeddings...")
#         save_dataset_embeddings(dataset, embedding_file_path)

#     dataset_embeddings = load_dataset_embeddings(embedding_file_path)
#     print("🤖 Chatbot is ready! Type 'exit' to quit.\n")

#     try:
#         dataset_embeddings = load_dataset_embeddings(embedding_file_path)
#         print("Loaded embeddings from file")
#     except FileNotFoundError:
#         print("Embedding file not found. Calculating embeddings...")
#         save_dataset_embeddings(dataset, embedding_file_path)
#         dataset_embeddings = load_dataset_embeddings(embedding_file_path)

#     while True:
#         user_question = input("You: ").strip()
#         if user_question.lower() == "exit":
#             print("Bye!")
#             break

#         user_emb = get_embedding(user_question)
#         answer, similarity = find_best_answer(user_question, user_emb, dataset, dataset_embeddings)

#         if answer:
#             print(f"\n🤖 Answer (similarity {similarity:.2f}): {answer}\n")
#         else:
#             print("\n🤖 Sorry, I don't have an answer for this question.\n")