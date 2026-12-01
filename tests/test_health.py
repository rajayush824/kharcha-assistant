from httpx import ASGITransport, AsyncClient

from app.main import app


async def test_live_returns_ok_without_touching_dependencies():
    # Arrange
    transport = ASGITransport(app=app)

    # Act
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health/live")

    # Assert
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
