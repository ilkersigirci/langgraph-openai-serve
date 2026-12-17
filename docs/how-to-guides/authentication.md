# Authentication

The package does not enforce authentication by default. Add it at the FastAPI
host layer while preserving the OpenAI client contract:

- use `Authorization: Bearer <api-key>`
- avoid custom auth headers for OpenAI-compatible routes
- keep health checks public if your platform needs unauthenticated probes

## API Key Middleware

```python title="app.py"
from fastapi import FastAPI, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
from starlette.status import HTTP_401_UNAUTHORIZED

from langgraph_openai_serve import LanggraphOpenaiServe

API_PREFIX = "/v1"
API_KEYS = {"sk-valid-key-1", "sk-valid-key-2"}


class APIKeyMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.url.path in {"/health", f"{API_PREFIX}/health"}:  # (1)!
            return await call_next(request)
        if not request.url.path.startswith(API_PREFIX):  # (2)!
            return await call_next(request)

        scheme, _, api_key = request.headers.get("Authorization", "").partition(" ")  # (3)!
        if scheme.lower() != "bearer" or api_key not in API_KEYS:
            return JSONResponse(  # (4)!
                status_code=HTTP_401_UNAUTHORIZED,
                headers={"WWW-Authenticate": "Bearer"},
                content={"detail": "Invalid or missing API key"},
            )

        return await call_next(request)

app = FastAPI()
app.add_middleware(APIKeyMiddleware)
LanggraphOpenaiServe(registry=registry, app=app).bind_openai_api(prefix=API_PREFIX)
```

1.  Leave health endpoints public when the deployment platform needs probes. To
    open the [API pages](../reference.md#openai-compatible-api) in a browser, also leave
    `/v1/openapi.json`, `/v1/docs`, and paths under `/v1/docs/` public: a browser
    cannot send the key for the page itself, only with the calls made from it.
2.  Apply this middleware only to the OpenAI API prefix it binds.
3.  Read the standard bearer token used by OpenAI-compatible clients.
4.  Return `401` with a standard authentication challenge when validation fails.

Clients then pass the key through normal OpenAI SDK configuration:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="sk-valid-key-1")
```

The included Chainlit client's separate browser login is documented in the
[Chainlit demo](../demo/chainlit.md#persistence-and-login).

## Production Notes

!!! danger "Treat API keys as secrets"

    Load keys from a secret manager or environment configuration. Never commit
    production credentials or send them to browser-side code.

- Store keys, OAuth client secrets, and signing secrets outside source code.
- Use HTTPS.
- Add rate limits, usage logging, key rotation, and revocation.
- OAuth2/JWT can work if the resulting access token is still supplied as a
  bearer token to OpenAI-compatible clients.
