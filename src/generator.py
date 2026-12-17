import ollama


def generate_answer(question, context):
    """
    Generate an answer using only the retrieved college policy.
    """

    prompt = f"""You are a strict college policy question-answering system.

Your task is to answer the user's question using ONLY the policy information provided below.

STRICT RULES:
1. Use only information explicitly stated in the policy text.
2. First determine whether the policy text actually answers the user's question.
3. If the policy text does NOT contain information that directly answers the question, reply EXACTLY:
"The information is not available in the provided college policy."
4. Do NOT provide advice, recommendations, suggestions, or instructions.
5. Do NOT tell the user to contact anyone or refer to another source.
6. Do NOT use general knowledge.
7. Do NOT infer or assume information.
8. Do NOT use a related but different policy to answer the question.
9. If the policy directly answers the question, use only the relevant information from the policy.
10. Keep the answer short and direct.
11. Do not list unrelated policy information.
12. Always write the answer as a complete, grammatically correct sentence.
13. Do not return sentence fragments.
14. Do not add information that is not explicitly stated in the policy.

POLICY INFORMATION:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = ollama.chat(
        model="qwen2.5:1.5b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"].strip()