from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/health")
def health_check() -> None:
    """Return 200 while the app is serving requests."""


@router.get("/version")
def version(request: Request) -> dict[str, str]:
    """Return the serving application's version."""
    return {"version": request.app.version}
