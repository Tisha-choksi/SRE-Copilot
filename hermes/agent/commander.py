"""
Hermes Incident Commander — orchestrates the LangGraph agent.

Responsibilities:
  - Open an incident record in SQLite
  - Search ChromaDB for similar past incidents (agent learns from history)
  - Feed the alert + similar incidents into the LangGraph ReAct loop
  - Extract the final resolution text
  - Persist the resolved incident to both SQLite and ChromaDB
"""

from langchain_core.messages import AIMessage, HumanMessage

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule

from hermes.agent.graph import create_graph, IncidentState
from hermes.agent.prompts import build_incident_context
from hermes.agent.tools import create_tools
from hermes.memory.store import IncidentStore
from hermes.memory.vector_store import VectorMemory

console = Console()


class HermesIncidentCommander:
    """
    Autonomous incident response powered by a local Ollama LLM via LangGraph.

    Inject the same InfrastructureSimulator instance used by the CLI so that
    tool calls (restart, scale, rollback) affect the same shared state.
    """

    def __init__(self, simulator, model_name: str = None):
        self.simulator = simulator
        self.incident_store = IncidentStore()
        self.vector_memory = VectorMemory()

        tools = create_tools(simulator, self.incident_store)
        self.graph, self.max_iter = create_graph(tools, model_name)

        # Surface the model name for display
        import os
        self.model = model_name or os.getenv("HERMES_MODEL", "qwen2.5:7b")

    # ------------------------------------------------------------------ #

    def respond_to_alert(self, alert: dict) -> dict:
        """
        Run a full incident response cycle.
        Returns {"incident_id": ..., "resolution": ...}.
        """
        self._print_alert_banner(alert)

        # Open incident + find similar past incidents
        incident_id = self.incident_store.open_incident(alert)
        similar = self.vector_memory.search(
            f"{alert.get('service')} {alert.get('description')}", k=3
        )

        # Build initial message
        initial = HumanMessage(content=build_incident_context(alert, incident_id, similar))

        initial_state: IncidentState = {
            "messages": [initial],
            "incident_id": incident_id,
            "alert": alert,
        }

        # Stream events from LangGraph so we can print progress in real time
        resolution = "Incident investigated."
        for event in self.graph.stream(
            initial_state,
            config={"recursion_limit": self.max_iter},
            stream_mode="values",
        ):
            msgs = event.get("messages", [])
            if not msgs:
                continue
            last = msgs[-1]
            if isinstance(last, AIMessage):
                # Print text content if present
                if isinstance(last.content, str) and last.content.strip():
                    console.print(Rule("[dim]Hermes[/dim]", style="dim"))
                    console.print(Markdown(last.content))
                    resolution = last.content
                # Print tool calls being made
                for tc in getattr(last, "tool_calls", []):
                    console.print(
                        f"  [cyan]⚙[/cyan] [bold]{tc['name']}[/bold] "
                        f"[dim]{tc['args']}[/dim]"
                    )

        # Persist resolution
        root_cause = self._extract_root_cause(resolution)
        self.incident_store.close_incident(incident_id, resolution, root_cause)
        self.vector_memory.add_incident(incident_id, alert, resolution)

        self._print_resolution_banner(incident_id)
        return {"incident_id": incident_id, "resolution": resolution}

    # ------------------------------------------------------------------ #

    def _extract_root_cause(self, text: str) -> str:
        for line in text.splitlines():
            if "root cause" in line.lower():
                return line.split(":", 1)[-1].strip()
        return ""

    def _print_alert_banner(self, alert: dict):
        sev = alert.get("severity", "warning")
        colour = "bold red" if sev == "critical" else "bold yellow"
        console.print(Panel(
            f"[{colour}]SERVICE:[/{colour}]     {alert.get('service')}\n"
            f"[{colour}]SEVERITY:[/{colour}]    {sev.upper()}\n"
            f"[{colour}]TYPE:[/{colour}]        {alert.get('type')}\n"
            f"[{colour}]DESCRIPTION:[/{colour}] {alert.get('description')}\n"
            f"[dim]Model: {self.model}[/dim]",
            title="[bold red] INCIDENT ALERT [/bold red]",
            border_style="red",
        ))

    def _print_resolution_banner(self, incident_id: str):
        console.print(Panel(
            f"Incident [bold cyan]{incident_id}[/bold cyan] resolved and saved to memory.",
            title="[bold green] RESOLVED [/bold green]",
            border_style="green",
        ))
