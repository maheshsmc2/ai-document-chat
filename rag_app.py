from openai import OpenAI

client = OpenAI()

# Sample document
document = """
AI is the simulation of human intelligence by machines.
RAG stands for Retrieval Augmented Generation.
It helps AI answer based on external data.
"""

def ask_document(question):
    prompt = f"""
    Answer the question using the document below.

    Document:
    {document}

    Question:
    {question}
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You answer based only on the provided document."},
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    print("RAG Demo (type 'exit' to quit)\n")

    while True:
        q = input("Ask: ")
        if q.lower() == "exit":
            break

        print("Answer:", ask_document(q), "\n")