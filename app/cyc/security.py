"""Host and Origin checks, a request size limit and response headers."""

from urllib.parse import urlsplit

from fastapi.responses import JSONResponse

from cyc.audio import MAX_BYTES

# Room for the multipart envelope and the transcript around the largest clip.
MAX_BODY = MAX_BYTES + 1024 * 1024
CSP = (
    "default-src 'self'; img-src 'self' data:; "
    "media-src 'self' blob:; object-src 'none'; base-uri 'none'; "
    "frame-ancestors 'none'; form-action 'self'"
)
HEADERS = [
    (b"content-security-policy", CSP.encode()),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"cross-origin-resource-policy", b"same-origin"),
]


class TooLarge(Exception):
    pass


def _hostname(netloc: str) -> str:
    netloc = netloc.lower()
    if netloc.startswith("["):
        return netloc[: netloc.find("]") + 1]
    return netloc.split(":")[0]


def refusal(headers: dict[str, str], allowed: tuple[str, ...]) -> str | None:
    host = headers.get("host", "").lower()
    if _hostname(host) not in allowed:
        return "This address is not allowed. Open the app at http://localhost."
    origin = headers.get("origin")
    if origin is not None and urlsplit(origin).netloc.lower() != host:
        return "Requests from other websites are not allowed."
    return None


class SecurityMiddleware:
    def __init__(self, app, allowed_hosts: tuple[str, ...]):
        self.app = app
        self.allowed_hosts = allowed_hosts

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            if scope["type"] == "websocket":
                return  # the app has no websockets
            return await self.app(scope, receive, send)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                message["headers"] = [*message["headers"], *HEADERS]
            await send(message)

        def reject(status: int, detail: str):
            return JSONResponse({"detail": detail}, status)(scope, receive, send_with_headers)

        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
        if problem := refusal(headers, self.allowed_hosts):
            return await reject(403, problem)

        too_large = "That upload is too large. A clip can be at most 50 MB."
        length = headers.get("content-length", "")
        if length.isdigit() and int(length) > MAX_BODY:
            return await reject(413, too_large)

        received = 0
        exceeded = False

        async def limited_receive():
            nonlocal received, exceeded
            message = await receive()
            received += len(message.get("body", b""))
            if received > MAX_BODY:
                exceeded = True
                raise TooLarge
            return message

        try:
            await self.app(scope, limited_receive, send_with_headers)
        except Exception:
            # Frameworks may wrap TooLarge; answer 413 whatever form it arrives in.
            if not exceeded:
                raise
            await reject(413, too_large)
