import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)


print("Started")

messages=[{"role":"system", "content" : "You are a helpful assistant. Keep responses short and concise."}]

while True:

    user_input = input("\nPrompt : ")

    if (user_input.lower() == 'quit'):
        print('bye')
        break;
    
    messages.append({"role":"user","content" :  user_input})

    reponse = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
    )

    assistant_message = reponse.choices[0].message.content

    messages.append({"role":"assistant","content" : assistant_message})

    print("\nAssistant: ", assistant_message)