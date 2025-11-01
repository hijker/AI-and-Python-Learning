import os
from dotenv import load_dotenv
from smolagents import CodeAgent, LiteLLMModel
from tools import calculator, getWeather, getTemparature, getCapital

load_dotenv()

model = LiteLLMModel(
    model_id="groq/llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)

agent = CodeAgent(
    tools = [calculator, getWeather, getTemparature, getCapital],
    model = model,
    verbosity_level=2
)

print ("Started")

while True:
    user_input = input("\nPrompt")

    if user_input.lower() == "quit":
        print("Done")
        break
    
    result = agent.run(user_input, reset = False)
    print(f"\nAssistant: {result}")
