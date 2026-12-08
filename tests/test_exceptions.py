import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.core.exceptions import UnsupportedFileTypeError, register_exception_handlers


@pytest.fixture
async def error_client() -> AsyncClient:
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/unsupported")
    async def unsupported() -> None:
        raise UnsupportedFileTypeError("Only PDF and TXT are supported.")

    @app.get("/items/{item_id}")
    async def get_item(item_id: int) -> dict[str, int]:
        return {"item_id": item_id}

    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


async def test_app_error_uses_its_status_and_code(error_client: AsyncClient) -> None:
    response = await error_client.get("/unsupported")
    assert response.status_code == 415
    assert response.json() == {
        "error": {
            "code": "unsupported_file_type",
            "message": "Only PDF and TXT are supported.",
        }
    }


async def test_validation_error_has_consistent_shape(error_client: AsyncClient) -> None:
    response = await error_client.get("/items/not-a-number")
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert isinstance(error["details"], list)


async def test_unknown_route_has_consistent_shape(error_client: AsyncClient) -> None:
    response = await error_client.get("/does-not-exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "http_error"
