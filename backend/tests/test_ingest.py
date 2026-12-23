import pytest

from app.ingest import IngestError, parse_github_url, read_sources


@pytest.mark.parametrize("url", [
    "https://github.com/Pallets/Flask", "github.com/Pallets/Flask.git", "Pallets/Flask", " https://www.github.com/Pallets/Flask/ ",
    "git@github.com:Pallets/Flask.git", "https://github.com/Pallets/Flask/tree/main/src?tab=readme#x",
])
def test_accepts_github_urls(url):
    ref = parse_github_url(url)
    assert (ref.owner, ref.name, ref.id) == ("Pallets", "Flask", "pallets__flask")


@pytest.mark.parametrize("url", [
    "", "https://gitlab.com/a/b", "https://github.com/onlyowner", "file:///etc/passwd", "ext::sh -c id/x",
    "https://github.com.evil.com/a/b", "https://evil.com/github.com/a/b", "--upload-pack=x/y", "a/..", "a/b\nc",
])
def test_rejects_everything_else(url):
    with pytest.raises(IngestError):
        parse_github_url(url)


def test_read_sources_filters(tmp_path):
    for name, text in {"a.py": "x", "z.md": "hi", "node_modules/b.js": "x", "big.py": "x" * 3000,
                       "logo.png": "x", "app.min.js": "x"}.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text)
    assert read_sources(tmp_path, max_kb=2, max_files=10) == ({"a.py": "x", "z.md": "hi"}, 1)
    assert read_sources(tmp_path, max_kb=2, max_files=1) == ({"a.py": "x"}, 2)
