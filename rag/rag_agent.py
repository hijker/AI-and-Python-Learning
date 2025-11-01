import os

from dotenv import load_dotenv
from openai import OpenAI
from retrive import retrive

load_dotenv()

client = OpenAI(
    api_key=os.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

def ask(question: str) -> str:
    context = retrive(question)
    
    system_prompt = """
        You are a helpful assistant that answers questions based ONLY on the provided context.
        If the answer is not in the context, say "I don't have that information in my documents."
        Do not make up answers.
    """
    
    user_prompt = f"""Context from documents:
    ---
    {context}
    ---
    Question : {question}
    
    Answer based on above context :"""
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role":"system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
            ]
    )
    
    return response.choices[0].message.content


# ── Chat loop ──
print("🤖 RAG Agent — Chat with your documents! (type 'quit' to exit)")
print("📄 Loaded: sample.txt")
print("-" * 50)

while True:
    user_input = input("\nYou : ")
    
    if user_input.lower() == "quit":
        print("👋 Goodbye!")
        break

    answer = ask(user_input)
    print(f"\nAssistant: {answer}")