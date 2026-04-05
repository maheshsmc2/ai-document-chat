from openai import OpenAI

client = OpenAI()

# 🧠 MEMORY STORAGE
messages = [
    {"role": "system", "content": "You are a helpful AI assistant."}
]

def chat_with_memory(user_input):
    # Add user message
    messages.append({"role": "user", "content": user_input})

    # Send full conversation
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages
    )

    # Get AI reply
    reply = response.choices[0].message.content

    # Store AI reply
    messages.append({"role": "assistant", "content": reply})

    return reply


if __name__ == "__main__":
    print("AI Chatbot with Memory (type 'exit' to quit)\n")

    while True:
        user_input = input("You: ")

        if user_input.lower() == "exit":
            break

        reply = chat_with_memory(user_input)
        print("AI:", reply, "\n")