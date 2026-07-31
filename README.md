# my-langc-course

A hands-on repository demonstrating core concepts of **LangChain** and **LangGraph**, including model integration (Google Gemini & Groq LLMs), LCEL (LangChain Expression Language) pipelines, streaming, batch execution, and schema inspection.

## Features

- **Multi-Provider LLM Setup**: Integration with `ChatGoogleGenerativeAI` and `ChatGroq`.
- **LCEL Chains**: Building runnable pipelines using `ChatPromptTemplate`, model, and `StrOutputParser`.
- **Execution Modes**: Support for `.invoke()`, `.batch()`, and `.stream()` for real-time output.
- **Schema Inspection**: Dynamic input/output schema validation for chains.
