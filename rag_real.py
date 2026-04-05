from openai import OpenAI
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

client = OpenAI()

text = """
Employees must work 8 hours daily.
Remote work allowed twice a week.
Leave requires manager approval.
"""

documents = [Document(page_content=text)]

splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=10)
docs = splitter.split_documents(documents)

embeddings = OpenAIEmbeddings()
db = FAISS.from_documents(docs, embeddings)

def ask_rag(question):
    results = db.similarity_search(question, k=2)
    context = "\n".join([doc.page_content for doc in results])

    prompt = f"""
Use the context below to answer the question.
If the answer is not in the context, say: "I could not find that in the document."

Context:
{context}

Question:
{question}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Answer only from the provided context."},
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content

while True:
    query = input("Ask: ")
    if query.lower() == "exit":
        break

    answer = ask_rag(query)
    print("Answer:", answer)