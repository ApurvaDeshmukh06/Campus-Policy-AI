from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# Load the AI model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Two example questions
question1 = "What is the minimum attendance required?"
question2 = "How much attendance do I need?"


# Convert questions into embeddings
embeddings = model.encode([question1, question2])


# Calculate similarity
similarity = cosine_similarity(
    [embeddings[0]],
    [embeddings[1]]
)[0][0]


print("Embedding generation successful!")
print("Number of questions:", len(embeddings))
print("Numbers per embedding:", len(embeddings[0]))
print("Similarity score:", similarity)