import logging
from collections.abc import Callable, Awaitable
from .policy import authorize


class SecurityGateway:
    """Check every tool call against the policy before running it.

    Denied calls never reach the executor and return status "denied".
    Approved calls run through the executor with the resolved path.
    """

    def __init__(self,
                 executor: Callable[[str, dict], Awaitable[object]],
                 logger: logging.Logger | None = None,
                 ) -> None:
        self.executor = executor
        self.logger = logger if logger is not None else logging.getLogger(__name__)

    async def execute(
        self,
        tool_name: str,
        arguments: dict,
    ) -> dict:
        decision = authorize(tool_name, arguments)

        self.logger.info(
            "tool=%s allowed=%s reason=%s",
            tool_name,
            decision.allowed,
            decision.reason,
        )

        if not decision.allowed:
            return {
                "status": "denied",
                "result": None,
                "reason": decision.reason,

            }

        approved_arguments = arguments.copy()
        approved_arguments["path"] = str(decision.resolved_path)

        try:
            result = await self.executor(tool_name, approved_arguments)
        except Exception:
            return {
                "status": "error",
                "result": None,
                "reason": "Tool execution failed.",
            }

        return {
            "status": "success",
            "result": result,
            "reason": None,
        }
