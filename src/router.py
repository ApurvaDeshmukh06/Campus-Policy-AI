from cache import check_cache, add_to_cache
from retriever import retrieve_information
from generator import generate_answer


# Get the user's question
question = input("Enter your question: ")


# Step 1: Check the semantic cache
cache_result = check_cache(question)


if cache_result["hit"]:
    # Cache HIT
    print("\nRoute: CACHE HIT")
    print("Similarity:", cache_result["similarity"])

    print("\nFinal Answer:")
    print(cache_result["answer"])


else:
    # Cache MISS
    print("\nRoute: CACHE MISS")
    print("Best cache similarity:", cache_result["similarity"])

    # Step 2: Retrieve relevant information
    results = retrieve_information(question)

    # Combine retrieved information
    context = "\n\n".join(
        result["text"] for result in results
    )

    # Step 3: Generate answer using Qwen
    answer = generate_answer(question, context)

    print("\nRetrieved Information:")
    for result in results:
        print("\n---")
        print(result["text"])
        print("Similarity:", result["similarity"])

    print("\nFinal Answer:")
    print(answer)

    # Step 4: Save the new answer to the semantic cache
    add_to_cache(question, answer)
    