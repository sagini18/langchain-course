from typing import Literal

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, StateGraph, MessagesState

from chains import revisor, first_responder
from tool_executor import execute_tools

MAX_ITERATIONS = 2

class AgentState(MessagesState):
    iterations: int

def draft_node(state: AgentState):
    """Draft a initial response"""
    print("\n[DRAFTER] Starting draft...")

    response = first_responder.invoke(
        input={"messages": state["messages"]}
        )

    print(f"[DRAFTER] Completed\n")
    return {"messages": [response], "iterations": 0}

def revise_node(state: AgentState):
    """Revise the answer based on tool results"""
    print("\n[REVISOR] Starting revision...")
    print("[REVISOR] Number of messages:", len(state["messages"]))

    response = revisor.invoke(input={"messages": state["messages"]})

    print(f"[REVISOR] Completed \n")

    return {"messages": [response], "iterations": state.get("iterations", 0) + 1}

def event_loop(state: AgentState) -> Literal["execute_tools", END]:
    """Determine whether to continue or end based on iteration count."""

    iterations = state.get("iterations", 0)
    print(f"[EVENT LOOP] Current iteration: {iterations}")

    if iterations >= MAX_ITERATIONS:
        return END
    
    return "execute_tools"

builder = StateGraph(AgentState)
builder.add_node("draft", draft_node)
builder.add_node("execute_tools", execute_tools)
builder.add_node("revise", revise_node)
builder.add_edge(START, "draft")
builder.add_edge("draft", "execute_tools")
builder.add_edge("execute_tools", "revise")
builder.add_conditional_edges("revise", event_loop, ["execute_tools", END])
graph = builder.compile()

print(graph.get_graph().draw_mermaid())

res = graph.invoke({
    "messages": [
        {
            "role": "user",
            "content": "Write about AI-Powered SOC / autonomous soc  problem domain, list startups that do that and raised capital."
        }
    ]
})

last_message = res["messages"][-1]
if isinstance(last_message, AIMessage) and last_message.tool_calls:
    print(last_message.tool_calls[0]["args"]["answer"])
print(res)