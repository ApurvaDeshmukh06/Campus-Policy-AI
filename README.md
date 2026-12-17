# 🧠 Campus Policy AI

AI-powered college policy assistant built with **Python, Streamlit, semantic retrieval, semantic caching, and a local Qwen 1.5B LLM**.

Campus Policy AI answers student questions using information from a college policy document. Before generating a new answer, the system checks whether a semantically similar question already exists in the cache.

---

## 🚀 Overview

Traditional FAQ systems often depend on exact keyword matches. This project uses **semantic similarity** so that questions with different wording can still be recognized as similar.

For example:

> "What is the minimum attendance requirement?"

and

> "How much attendance do I need?"

can be recognized as semantically similar.

The system follows a simple pipeline:

```text
User Question
      ↓
Semantic Cache Check
      ↓
 ┌───────────────┐
 │ Cache Hit?    │
 └───────┬───────┘
         │
    ┌────┴─────┐
    ↓          ↓
   YES         NO
    ↓          ↓
Cached      Semantic
Answer      Retrieval
               ↓
          Relevant Policy
             Sections
               ↓
          Qwen 1.5B LLM
               ↓
         Grounded Answer
               ↓
          Save to Cache

✨ Features
- 🔍 Semantic question matching
- ⚡ Semantic cache for repeated or similar questions
- 📚 Policy-aware information retrieval
- 🤖 Local Qwen 1.5B language model
- 🛡️ Grounded answers based on provided college policy
- 📊 Cache hit/miss tracking
- 📈 Session cache hit-rate statistics
- 🌙 Dark and light UI themes
- 💬 Quick-question shortcuts
- 📄 College policy browser
- 🖥️ Streamlit web interface
- 🔒 Local LLM inference through Ollama
🛠️ Tech Stack
Programming & Frameworks
- Python
- Streamlit
AI / NLP
- Sentence Transformers
- all-MiniLM-L6-v2
- Cosine similarity
- Ollama
- Qwen 2.5 1.5B
Libraries
- scikit-learn
- sentence-transformers
- ollama
- streamlit
🧩 How It Works
1. User asks a question
The user enters a college-policy-related question through the Streamlit interface.
Example:
What is the minimum attendance requirement?

2. Semantic cache check
The question is converted into an embedding using:
all-MiniLM-L6-v2

The embedding is compared with previously cached questions using cosine similarity.
If the similarity reaches the cache threshold, the cached answer is returned.
CACHE HIT

This avoids unnecessary retrieval and LLM generation.
3. Semantic retrieval
If there is no suitable cached answer, the system searches the college policy document.
Policy sections are converted into embeddings and compared with the user's question.
The most relevant policy sections are selected.
CACHE MISS
      ↓
Semantic Retrieval
      ↓
Top Relevant Policy Sections

4. Relevance filtering
Retrieved sections are checked against a relevance threshold before being passed to the generator.
This helps prevent weakly related policy sections from being used as context.
5. Answer generation
The retrieved policy information is passed to the local:
Qwen 2.5 1.5B

model through Ollama.
The generation prompt instructs the model to use only the supplied policy information and avoid unsupported assumptions.
6. Cache the answer
After generating an answer, the question and answer are saved to:
data/cache_data.json

A similar question can therefore receive the cached answer on a future request.
📁 Project Structure
semantic-rag-router/
│
├── assets/
│   ├── dashboard.png
│   ├── cache-hit.png
│   ├── cache-miss.png
│   └── demo.gif
│
├── data/
│   ├── college_policy.txt
│   └── cache_data.json
│
├── src/
│   ├── cache.py
│   ├── embeddings.py
│   ├── generator.py
│   ├── retriever.py
│   └── router.py
│
├── .gitignore
├── app.py
├── README.md
└── requirements.txt

🖥️ Application Screenshots
Dashboard

Cache Hit

Cache Miss

🎬 Demo

The demo shows the application handling a question through the semantic retrieval pipeline and subsequently recognizing a similar question through the semantic cache.
⚙️ Installation
1. Clone the repository
git clone <YOUR-GITHUB-REPOSITORY-URL>
cd semantic-rag-router

2. Create a virtual environment
python -m venv .venv

Activate it on Windows:
.venv\Scripts\activate

3. Install Python dependencies
pip install -r requirements.txt

4. Install Ollama
Install Ollama on your system and make sure the Ollama service is running.
Then download the Qwen model:
ollama pull qwen2.5:1.5b

5. Run the application
streamlit run app.py

The application will open in your browser.
💬 Example Questions
Try questions such as:
What is the minimum attendance requirement?

What happens if my attendance is below 75%?

What happens if I submit an assignment late?

What should students carry when attending an examination?

What are the library timings?

What should students do if laboratory equipment is damaged?

🧠 Semantic Caching
One of the main ideas demonstrated by this project is semantic caching.
Instead of checking whether two questions are exactly identical, the system compares their embeddings.
For example:
Question 1:
What is the minimum attendance requirement?

Question 2:
How much attendance do I need?

Although the wording is different, their meanings are similar.
This allows the system to reuse previously generated answers when appropriate.
🛡️ Grounded Answering
The generator is instructed to answer using only the retrieved college policy.
If the provided policy does not contain information that directly answers a question, the system is instructed to return:
The information is not available in the provided college policy.

This helps reduce unsupported or hallucinated answers.
📊 Example Flow
First question
User Question
     ↓
CACHE MISS
     ↓
Retrieve relevant policy
     ↓
Generate answer using Qwen
     ↓
Save answer to cache

Similar question later
User Question
     ↓
Semantic Cache Check
     ↓
CACHE HIT
     ↓
Return cached answer

🎯 Project Goals
This project was built to explore practical applications of:
- Retrieval-Augmented Generation (RAG)
- Semantic search
- Vector embeddings
- Cosine similarity
- Semantic caching
- Local LLM inference
- Grounded question answering
The main focus is understanding how retrieval and caching can be combined to build a more efficient question-answering system.

🔮 Future Improvements
Possible future improvements include:
- Persistent vector storage
- Larger and more diverse policy documents
- Better document chunking
- Improved retrieval evaluation
- More comprehensive cache evaluation
- Query and answer quality metrics
- Support for multiple policy documents
- User authentication
- Deployment to a cloud environment
- Evaluation against a larger question-answer dataset

👨‍💻 Author
Apurva Deshmukh