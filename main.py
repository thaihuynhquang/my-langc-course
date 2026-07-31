from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
from importlib.metadata import version
load_dotenv()


core_version = version("langchain-core")
graph_version = version("langgraph")
print(f"langchain-core version: {core_version}")
print(f"langgraph version: {graph_version}")

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

def main():
  # test Google GenAI
  llm_google_genai = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.7
  )
  response_google_genai = llm_google_genai.invoke([
    HumanMessage(content="short introduce about langchain")
  ])
  print(f"Response Google GenAI: {response_google_genai.content}")

  # test Groq
  llm_groq = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7
  )
  response_groq = llm_groq.invoke([
    HumanMessage(content="short introduce about langchain")
  ])
  print(f"Response Groq: {response_groq.content}")


if __name__ == "__main__":
  main()
