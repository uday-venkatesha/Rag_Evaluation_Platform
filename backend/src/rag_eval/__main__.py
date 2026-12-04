"""`python -m rag_eval`: a startup self-check.

Loads config, sets up logging and prints a safe summary. If config is broken it exits
with code 1 and a clear message. This is the same "fail fast" check every real service
should run at boot.
"""

import sys

from rag_eval import __version__
from rag_eval.config import ConfigError, get_settings
from rag_eval.logging_config import configure_logging, get_logger


def main() -> int:
    try:
        settings = get_settings()
    except ConfigError as exc:
        print(f"[config error] {exc}", file=sys.stderr)
        return 1

    configure_logging(settings.log_level, json_logs=settings.app_env == "prod")
    log = get_logger(__name__)
    log.info(
        "startup_check_ok",
        version=__version__,
        app_env=settings.app_env,
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
        langsmith_tracing=settings.langsmith_tracing,
        openai_api_key=str(settings.openai_api_key),  # prints '**********', never the key
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
