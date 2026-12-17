from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def retrieve_information(question):
    """
    Retrieve the most relevant college policy sections.

    Each retrieved chunk keeps its policy heading so that
    the generator receives clearer and more meaningful context.
    """

    # Read the college policy document
    with open("data/college_policy.txt", "r", encoding="utf-8") as file:
        document = file.read()

    # --------------------------------------------------
    # Build policy-aware sections
    # --------------------------------------------------

    sections = []
    current_heading = None
    current_content = []

    for line in document.splitlines():

        line = line.strip()

        if not line:
            continue

        # Detect uppercase policy headings
        if (
            line.isupper()
            and 4 <= len(line) <= 100
            and not line.endswith((".", ":", ","))
        ):

            # Save previous section
            if current_heading and current_content:

                sections.append(
                    {
                        "heading": current_heading,
                        "text": "\n\n".join(current_content)
                    }
                )

            current_heading = line
            current_content = []

        else:
            current_content.append(line)

    # Save final section
    if current_heading and current_content:

        sections.append(
            {
                "heading": current_heading,
                "text": "\n\n".join(current_content)
            }
        )

    # If no headings were detected, fall back to paragraph chunks
    if not sections:

        chunks = [
            chunk.strip()
            for chunk in document.split("\n\n")
            if chunk.strip()
        ]

        sections = [
            {
                "heading": "COLLEGE POLICY",
                "text": chunk
            }
            for chunk in chunks
        ]

    # --------------------------------------------------
    # Create policy-aware text for embeddings
    # --------------------------------------------------

    section_texts = [
        f"{section['heading']}\n\n{section['text']}"
        for section in sections
    ]

    # --------------------------------------------------
    # Create embeddings
    # --------------------------------------------------

    section_embeddings = model.encode(section_texts)

    question_embedding = model.encode([question])

    # --------------------------------------------------
    # Calculate cosine similarity
    # --------------------------------------------------

    similarities = cosine_similarity(
        question_embedding,
        section_embeddings
    )[0]

    # --------------------------------------------------
    # Select top 2 sections
    # --------------------------------------------------

    top_indices = similarities.argsort()[-2:][::-1]

    retrieved_chunks = []

    for index in top_indices:

        retrieved_chunks.append(
            {
                "text": section_texts[index],
                "similarity": float(similarities[index])
            }
        )

    return retrieved_chunks