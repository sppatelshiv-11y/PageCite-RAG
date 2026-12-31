"""Small fixed-window global guard for a single-process free demo."""
from threading import Lock
from time import monotonic

from fastapi.responses import JSONResponse


class DemoRateLimitMiddleware:
    LIMITS = {"/auth/register": 10, "/auth/login": 25, "/auth/token": 25,
              "/documents/upload": 3, "/chat/ask": 12}

    def __init__(self, app, enabled: bool):
        self.app = app
        self.enabled = enabled
        self.lock = Lock()
        self.counters = {}
        self.minute = -1

    async def __call__(self, scope, receive, send):
        path = scope.get("path")
        if self.enabled and scope["type"] == "http" and scope.get("method") == "POST" and path in self.LIMITS:
            now = monotonic()
            minute = int(now // 60)
            with self.lock:
                if minute != self.minute:
                    self.counters.clear()
                    self.minute = minute
                count = self.counters.get(path, 0)
                blocked = count >= self.LIMITS[path]
                if not blocked:
                    self.counters[path] = count + 1
            if blocked:
                return await JSONResponse({"detail": "Public demo rate limit reached; please retry shortly"},
                                          status_code=429, headers={"Retry-After": str(60 - int(now % 60))})(scope, receive, send)
        return await self.app(scope, receive, send)
