from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

router = APIRouter(include_in_schema=False)


@router.get("/docs")
def scalar() -> FileResponse:
    """Return the Scalar page, which reads the OpenAPI schema beside it."""
    return FileResponse(Path(__file__).with_name("scalar.html"))
