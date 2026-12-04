"""
Startup self-check. Run it with:   python -m rag_eval   (or:  make doctor)

WHAT IT DOES
------------
1. Loads the settings from .env (and checks they are valid).
2. Sets up logging.
3. Prints a short, SAFE summary (the API key is shown as **********).

If the settings are broken, it prints a clear error and exits with code 1.
(Exit code 0 = success, anything else = failure. Scripts and CI rely on this.)
"""

import sys

from rag_eval import __version__
from rag_eval.config import ConfigError, get_settings
from rag_eval.logging_config import configure_logging, get_logger


def main() -> int:
    # Step 1: load settings. If something is wrong, show the message and stop.
    try:
        settings = get_settings()
    except ConfigError as error:
        print(f"[config error] {error}", file=sys.stderr)
        return 1

    # Step 2: set up logging. In production we print JSON; otherwise readable text.
    use_json = settings.app_env == "prod"
    configure_logging(settings.log_level, json_logs=use_json)
    log = get_logger(__name__)

    # Step 3: print a summary. str(SecretStr) gives "**********", never the real key.
    log.info(
        "startup_check_ok",
        version=__version__,
        app_env=settings.app_env,
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
        langsmith_tracing=settings.langsmith_tracing,
        openai_api_key=str(settings.openai_api_key),
    )
    return 0


# This block only runs when the file is started directly (python -m rag_eval),
# not when another file imports it.
if __name__ == "__main__":
    sys.exit(main())
