from handbook_rag.ingest.parse import chunk_sections, detect_heading, sections_from_pages


def test_detect_numbered_heading():
    h = detect_heading("5.3.2 Attendance")
    assert h and h.num == "5.3.2" and h.level == 3 and h.title == "Attendance"


def test_detect_section_word_heading():
    h = detect_heading("SECTION 5: ACADEMIC POLICIES")
    assert h and h.level == 1 and h.num == "5"


def test_sentence_list_item_is_not_heading():
    line = "1. Students must wear their IDs at all times while inside the campus premises."
    assert detect_heading(line) is None


def test_sections_carry_breadcrumb_and_pages():
    pages = [
        (1, "SECTION 5: ACADEMIC POLICIES\n5.3 Attendance Rules\nStudents are expected to attend."),
        (2, "Absences beyond the limit result in a failing grade.\n5.4 Grading\nGrades are given."),
    ]
    chunks = chunk_sections(sections_from_pages(pages), min_chars=10)
    att = chunks[0]
    assert att.section_id == "5.3"
    assert att.breadcrumb.startswith("5 ")
    assert (att.page_start, att.page_end) == (1, 2)
    assert "failing grade" in att.text
    assert att.citation == "5.3 Attendance Rules (pp. 1-2)"
    assert chunks[1].section_id == "5.4"


def test_long_sections_are_windowed():
    text = "This is a sentence. " * 200
    chunks = chunk_sections(sections_from_pages([(1, "1.1 Long\n" + text)]), max_chars=500)
    assert len(chunks) > 1
    assert all(len(c.text) <= 500 for c in chunks)
    assert {c.section_id for c in chunks} == {"1.1"}
