import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# A chain: Prompt → LLM → Parse (always the same path)
chain = (
    ChatPromptTemplate.from_template("Explain {topic} in 2 sentences.")
    | ChatOpenAI(model="llama-3.3-70b-versatile",
                base_url="https://api.groq.com/openai/v1",
                api_key=os.getenv("GROQ_API_KEY"),)
    | StrOutputParser()
)

result = chain.invoke({"topic": "US iran war"})
print(result)
