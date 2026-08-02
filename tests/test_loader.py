"""Unit tests for app.loader."""

from pathlib import Path

from app.loader import load_documents, load_file


def test_load_txt(tmp_path: Path):
    course_dir = tmp_path / "course_1"
    course_dir.mkdir()
    file_path = course_dir / "notes.txt"
    file_path.write_text("This is a sufficiently long piece of course text for testing.")

    docs = load_file(file_path, course="course_1")
    assert len(docs) == 1
    assert docs[0].doc_type == "txt"
    assert docs[0].course == "course_1"
    assert "sufficiently long" in docs[0].text


def test_load_csv(tmp_path: Path):
    course_dir = tmp_path / "course_1"
    course_dir.mkdir()
    file_path = course_dir / "grades.csv"
    file_path.write_text("student,grade\nAlice,90\nBob,85\n")

    docs = load_file(file_path, course="course_1")
    assert len(docs) == 1
    assert "Alice" in docs[0].text
    assert docs[0].doc_type == "csv"


def test_skip_empty_txt(tmp_path: Path):
    course_dir = tmp_path / "course_1"
    course_dir.mkdir()
    file_path = course_dir / "empty.txt"
    file_path.write_text("   ")

    docs = load_file(file_path, course="course_1")
    assert docs == []


def test_skip_unsupported_extension(tmp_path: Path):
    course_dir = tmp_path / "course_1"
    course_dir.mkdir()
    file_path = course_dir / "audio.mp3"
    file_path.write_bytes(b"not a real audio file")

    docs = load_file(file_path, course="course_1")
    assert docs == []


def test_load_documents_walks_course_dirs(tmp_path: Path):
    (tmp_path / "course_1").mkdir()
    (tmp_path / "course_2").mkdir()
    (tmp_path / "course_1" / "a.txt").write_text("Some meaningful course content here.")
    (tmp_path / "course_2" / "b.txt").write_text("More meaningful course content here.")

    docs = load_documents(str(tmp_path))
    courses = {d.course for d in docs}
    assert courses == {"course_1", "course_2"}


def test_load_documents_missing_dir(tmp_path: Path):
    missing = tmp_path / "does_not_exist"
    docs = load_documents(str(missing))
    assert docs == []
