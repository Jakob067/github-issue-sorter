import joblib
import pytest

from sorter.web import create_app


@pytest.fixture
def client(bundle, tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path)
    return create_app(path).test_client()


def test_start_page(client):
    response = client.get("/")
    html = response.get_data(as_text=True)
    assert response.status_code == 200
    assert "GitHub Issue Sorter" in html and "Analyze issue" in html
    assert '<label for="title">' in html and "microsoft/vscode" in html


def test_valid_analysis_without_description(client):
    response = client.post("/", data={"title": "Editor crashes when saving file"})
    html = response.get_data(as_text=True)
    assert response.status_code == 200
    assert 'class="prediction cat-bug">Bug<' in html
    assert 'href="https://github.com/microsoft/vscode/issues/' in html
    assert 'value="Editor crashes when saving file"' in html  # input stays editable


def test_empty_title_is_rejected(client):
    response = client.post("/", data={"title": "   ", "body": "something"})
    assert response.status_code == 400
    assert "Please enter an issue title." in response.get_data(as_text=True)


def test_no_similar_issues_message(client):
    html = client.post("/", data={"title": "zxqv blorptastic"}).get_data(as_text=True)
    assert "No language signal" in html and "No sufficiently similar historical issue" in html


def test_missing_model_names_training_command(tmp_path):
    client = create_app(tmp_path / "none.joblib").test_client()
    assert "python -m sorter.training train" in client.get("/").get_data(as_text=True)
    response = client.post("/", data={"title": "Crash"})
    assert response.status_code == 503


def test_user_input_and_issue_titles_are_escaped(client, bundle, tmp_path):
    payload = '<script>alert("x")</script> editor crashes'
    html = client.post("/", data={"title": payload}).get_data(as_text=True)
    assert "<script>alert" not in html and "&lt;script&gt;" in html

    hostile = dict(bundle, index_meta=[dict(m, title='<img src=x onerror=alert(1)> editor crashes')
                                       for m in bundle["index_meta"]])
    path = tmp_path / "hostile.joblib"
    joblib.dump(hostile, path)
    html = create_app(path).test_client().post("/", data={"title": "editor crashes when saving"}).get_data(as_text=True)
    assert "<img src=x" not in html and "&lt;img src=x onerror=alert(1)&gt;" in html


def test_oversized_request_is_refused(client):
    response = client.post("/", data={"title": "Crash", "body": "x" * 300_000})
    assert response.status_code == 413
