from langchain_course.graph.graph import app

if __name__ == "__main__":
    print("Hello Agentic Rag")
    print(app.invoke(input={"question": "What is agent memory?"}))
