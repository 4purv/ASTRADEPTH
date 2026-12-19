from fastapi.testclient import TestClient
from backend.main import app

client=TestClient(app)


def test_health_and_invalid_paths():
    assert client.get('/api/health').json()['status']=='ok'
    assert client.get('/api/jobs/not-a-uuid').status_code==404
    assert client.post('/api/jobs',files={'image':('bad.exe',b'x')}).status_code==422


def test_cross_origin_upload_rejected():
    response=client.post('/api/jobs',headers={'Origin':'https://example.com'},files={'image':('test.png',b'x')})
    assert response.status_code==403


def test_missing_upload_is_validation_error():
    assert client.post('/api/jobs').status_code==422
