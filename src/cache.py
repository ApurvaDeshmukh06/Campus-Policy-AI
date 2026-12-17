import json
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Load cached questions and answers
with open("data/cache_data.json", "r") as file:
    cached_data = json.load(file)


def check_cache(question, threshold=0.80):
    """
    Check whether a semantically similar question already exists
    in the cache.
    """

    best_similarity = 0
    best_answer = None

    # Convert the new question into an embedding once
    question_embedding = model.encode([question])

    # Compare with each cached question
    for item in cached_data:
        cached_embedding = model.encode([item["question"]])

        similarity = cosine_similarity(
            question_embedding,
            cached_embedding
        )[0][0]

        if similarity > best_similarity:
            best_similarity = similarity
            best_answer = item["answer"]

    if best_similarity >= threshold:
        return {
            "hit": True,
            "answer": best_answer,
            "similarity": best_similarity
        }

    return {
        "hit": False,
        "answer": None,
        "similarity": best_similarity
    }


def add_to_cache(question, answer):
    """
    Save a new question and its generated answer to the cache.
    """

    new_item = {
        "question": question,
        "answer": answer
    }

    cached_data.append(new_item)

    with open("data/cache_data.json", "w") as file:
        json.dump(cached_data, file, indent=4)

    print("New answer added to cache.")