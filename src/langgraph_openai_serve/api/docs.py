"""The API's docs page and the requests its OpenAPI schema shows."""

from typing import Any

from fastapi import FastAPI
from scalar_fastapi import AgentScalarConfig, add_scalar_reference

_SDK_CLIENT = """\
from openai import OpenAI

# Reads OPENAI_BASE_URL and OPENAI_API_KEY.
client = OpenAI()
"""


def add_docs(app: FastAPI, *, model: str) -> None:
    """Serve Scalar at ``/docs``, with example requests that ``model`` answers."""

    def openapi() -> dict[str, Any]:
        schema = FastAPI.openapi(app)
        _add_examples(
            schema["paths"]["/responses"]["post"],
            {"model": model, "input": "Hello"},
            f"""\
response = client.responses.create(
    model="{model}",
    input="Hello",
)
print(response.output_text)
""",
        )
        _add_examples(
            schema["paths"]["/chat/completions"]["post"],
            {"model": model, "messages": [{"role": "user", "content": "Hello"}]},
            f"""\
completion = client.chat.completions.create(
    model="{model}",
    messages=[{{"role": "user", "content": "Hello"}}],
)
print(completion.choices[0].message.content)
""",
        )
        return schema

    # Without examples, Scalar fills every field with an empty value, which the
    # API rejects.
    app.openapi = openapi  # ty: ignore[invalid-assignment] - FastAPI's documented way to extend the schema.
    add_scalar_reference(
        app,
        route="/docs",
        # Relative, because the host mounts this app under a prefix.
        openapi_url="openapi.json",
        scalar_js_url="https://cdn.jsdelivr.net/npm/@scalar/api-reference@1",
        authentication={"preferredSecurityScheme": "HTTPBearer"},
        # These are JSON schemas, easily mistaken for the API's models.
        hide_models=True,
        # The rest would contact scalar.com.
        with_default_fonts=False,
        telemetry=False,
        hide_client_button=True,
        show_developer_tools="never",
        agent=AgentScalarConfig(disabled=True),
        overrides={"mcp": {"disabled": True}},
    )


def _add_examples(
    operation: dict[str, Any], request: dict[str, Any], sdk_call: str
) -> None:
    operation["requestBody"]["content"]["application/json"]["examples"] = {
        "text": {"summary": "Text", "value": request},
        "streaming": {"summary": "Streaming", "value": request | {"stream": True}},
    }
    operation["x-codeSamples"] = [
        {"lang": "python", "label": "OpenAI Python", "source": _SDK_CLIENT + sdk_call}
    ]
