from __future__ import annotations

class ReplSandbox:
    def __init__(self) -> None:
        self._sessions: dict[str, dict] = {}

    def create_session(self, session_id: str) -> str:
        self._sessions[session_id] = {"__builtins__": __builtins__}
        return session_id

    def get_namespace(self, session_id: str) -> dict:
        if session_id not in self._sessions:
            raise KeyError(f"Unknown session: {session_id!r}")
        return self._sessions[session_id]

    def inject(self, session_id: str, var_name: str, value) -> None:
        self.get_namespace(session_id)[var_name] = value

    def destroy_session(self, session_id: str) -> None:
        del self._sessions[session_id]
