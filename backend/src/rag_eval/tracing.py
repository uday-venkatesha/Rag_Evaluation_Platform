"""
Tracing with LangSmith: a recording of every step of every question.

WHAT IS A TRACE?
----------------
A log line says "something happened". A TRACE shows the whole journey of ONE
request, step by step, with the exact inputs, outputs and timing of each step:

    rag_pipeline  (1.4s)                        question -> answer
    ├── retrieve  (0.3s)                        question -> 5 chunks (you can read them!)
    └── generate  (1.1s)                        chunks + question -> answer, tokens

When an answer is wrong you open its trace and SEE why: were the right chunks
retrieved? Did the LLM ignore them? This is called "observability".

HOW IT'S TURNED ON
------------------
In .env:
    LANGSMITH_TRACING=true
    LANGSMITH_API_KEY=lsv2_...
    LANGSMITH_PROJECT=rag-eval-dashboard    (traces are grouped by project)

Functions marked with `@traceable` (from the langsmith library) are recorded.
When tracing is off, `@traceable` does nothing, so the same code runs either way
(tests always run with tracing off).
"""

import os

from rag_eval.config import Settings


def configure_tracing(settings: Settings) -> bool:
    """
    Pass our settings on to the langsmith library, which reads environment variables.
    (Our settings may come from the .env file, which the library doesn't read itself.)
    Returns True if tracing is on.
    """
    if not settings.langsmith_tracing or settings.langsmith_api_key is None:
        os.environ["LANGSMITH_TRACING"] = "false"
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    return True


def flush_traces() -> None:
    """
    Traces are sent in the background. Before a short program exits, wait until
    they are all sent, otherwise the last few could be lost.
    """
    from langsmith.run_trees import get_cached_client

    get_cached_client().flush()


def trace_url_template(settings: Settings) -> str | None:
    """
    The web address of a trace in the LangSmith website, with "{trace_id}" left
    as a blank to fill in. The dashboard fills it in to link each question to its trace.

        https://smith.langchain.com/o/<org id>/projects/p/<project id>/r/{trace_id}?poll=true

    The org id and project id are looked up ONCE by asking LangSmith (one request).
    Returns None if tracing is off or LangSmith can't be reached: then the
    dashboard just shows the trace id without a link.
    """
    if not configure_tracing(settings):
        return None
    try:
        from langsmith import Client

        client = Client()
        project = client.read_project(project_name=settings.langsmith_project)
        # (_host_url is the website address, e.g. https://smith.langchain.com)
        host = client._host_url
        return f"{host}/o/{project.tenant_id}/projects/p/{project.id}/r/{{trace_id}}?poll=true"
    except Exception:
        return None
