from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

def demo_basic_chain():
  """Demostrates a basic chan using LCEL and Runnables."""

  # Define the prompt template using LCEL
  prompt = ChatPromptTemplate.from_template(
    "you are a helpful assistant. Answer the question: {question}"
  )
  model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
  # model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)
  parser = StrOutputParser()

  # Compose with pipe operator
  chain = prompt | model | parser

  # Execute the chain with a input
  result = chain.invoke({"question": "What is LangChain?"})
  print("===================")
  print(f"Response: {result}")

  return chain

def demo_batch_execution():
  """Demostrates batch execution of a chain."""
  prompt = ChatPromptTemplate.from_template(
    "Translate to vietnamese: {text}"
  )
  # model = ChatGroq(model="llama-3.3-70b-versatile")
  model = ChatGoogleGenerativeAI(model="gemini-3.5-flash")
  parser = StrOutputParser()

  # Compose with pipe operator
  chain = prompt | model | parser

  # Batch - run with multiple inputs
  inputs = [
    {"text": "Demo stream realtime output with LCEL"},
    {"text": "Demo schema inspection"},
    {"text": "LCEL and Runnable chains"},
  ]
  results = chain.batch(inputs)
  for input, result in zip(inputs, results):
    print("===================")
    print(f"Input: {input['text']}")
    print(f"Response: {result}")

def demo_streaming():
  """Demostrate streaming output"""
  prompt = ChatPromptTemplate.from_template(
    "Write a haiku about: {topic}"
  )
  # model = ChatGroq(model="llama-3.3-70b-versatile")
  model = ChatGoogleGenerativeAI(model="gemini-3.5-flash")
  parser = StrOutputParser()

  chain = prompt | model | parser

  print("\n============== Stream Mode =============")
  for chunk in chain.stream({"topic": "LLM programming"}):
    print(chunk, end="", flush=True)

def demo_schema_inspection():
  prompt = ChatPromptTemplate.from_template(
    "Translate to vietnamese: {text}"
  )
  model = ChatGoogleGenerativeAI(model="gemini-3.5-flash")
  parser = StrOutputParser()

  chain = prompt | model | parser

  # Inspect input schema
  print("\n============== Input Schema =============")
  input_schema = chain.input_schema
  print(input_schema)
  print(input_schema.model_json_schema())
  

  # Inspect output schema
  print("\n============== Output Schema =============")
  output_schema = chain.output_schema
  print(output_schema)
  print(output_schema.model_json_schema())


if __name__ == "__main__":
  demo_schema_inspection()
