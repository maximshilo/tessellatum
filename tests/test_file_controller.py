"""The document's files on their own: a fake window stands in for the host (opening, saving, closing and recovery are
tested end to end in ``test_project``, ``test_recovery`` and ``test_welcome``)."""

from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from tessellatum.gui.file_controller import (  # noqa: E402
    DISCARD_CHANGES, KEEP_WORKING, RECENT_MAX, SAVE_CHANGES, FileController,
)


class _Document:
    def __init__(self, project=None, source=None):
        self.project, self.picture = project, source

    def project_path(self):
        return self.project

    def source(self):
        return self.picture


class _History:
    def __init__(self, clean=True):
        self.clean = clean

    def is_clean(self):
        return self.clean


class _Welcome:
    def __init__(self):
        self.shown = []

    def set_recent(self, projects, pictures):
        self.shown.append((list(projects), list(pictures)))


class _Window:
    """What the files read of the window: its document, its history, its preferences store and its welcome page."""

    def __init__(self, document=None, store=None, clean=True, answer=KEEP_WORKING):
        self.document = document or _Document()
        self.history = _History(clean)
        self._store = store
        self._record_scheduled = False
        self.current_image_bgr = None
        self.welcome = _Welcome()
        self.answer = answer
        self.asked = []

    def _ask_unsaved(self, name):
        self.asked.append(name)
        return self.answer


def _picture(path=None, name=None):
    return SimpleNamespace(path=path, name=name)


def test_a_file_dialog_starts_in_the_projects_folder_else_the_pictures_else_its_own(tmp_path):
    picture = _picture(tmp_path / "pictures" / "cat.png", "cat.png")
    project = tmp_path / "projects" / "cat.tessellatum"
    assert FileController(_Window(_Document(project, picture))).folder() == str(project.parent)
    assert FileController(_Window(_Document(None, picture))).folder() == str(picture.path.parent)
    assert FileController(_Window(_Document(None, _picture(None, "Pasted picture.png")))).folder() == ""
    assert FileController(_Window()).folder() == ""


def test_the_document_is_named_after_its_project_else_its_picture(tmp_path):
    project = tmp_path / "cat.tessellatum"
    assert FileController(_Window(_Document(project, _picture(name="cat.png")))).document_name() == "cat.tessellatum"
    assert FileController(_Window(_Document(None, _picture(name="cat.png")))).document_name() == "cat.png"
    assert FileController(_Window()).document_name() == "Untitled"


def test_the_recent_lists_put_the_latest_first_once_and_keep_the_last_few(tmp_path):
    window = _Window()  # no preferences store: kept for the session
    files = FileController(window)
    paths = [tmp_path / f"project{index}.tessellatum" for index in range(RECENT_MAX + 3)]
    for path in paths:
        files._remember_recent(path)
    files._remember_recent(paths[5])
    recent = files.recent_projects()
    assert len(recent) == RECENT_MAX and recent[0] == paths[5].absolute() and recent.count(paths[5].absolute()) == 1
    assert files.recent_pictures() == []
    assert window.welcome.shown[-1] == (recent, [])  # the welcome page shows each change


def test_forgetting_takes_a_file_off_both_lists_and_clearing_empties_them(tmp_path):
    window = _Window()
    files = FileController(window)
    project, picture = tmp_path / "cat.tessellatum", tmp_path / "cat.png"
    files._remember_recent(project)
    files._remember_recent(picture, "recent/pictures")
    files._remember_recent(project, "recent/pictures")
    files.forget_recent(project.absolute())
    assert files.recent_projects() == [] and files.recent_pictures() == [picture.absolute()]
    files.clear_recent()
    assert files.recent_projects() == [] and files.recent_pictures() == []
    assert window.welcome.shown[-1] == ([], [])


def test_the_recent_lists_are_kept_in_the_preferences_store_when_there_is_one(tmp_path):
    class _Store(dict):
        def value(self, key, default=None):
            return self.get(key, default)

        def setValue(self, key, value):
            self[key] = value

    store = _Store({"recent/projects": str(tmp_path / "old.tessellatum")})  # one path, as a store may give it back
    files = FileController(_Window(store=store))
    assert files.recent_projects() == [tmp_path / "old.tessellatum"]
    files._remember_recent(tmp_path / "new.tessellatum")
    assert store["recent/projects"] == [str((tmp_path / "new.tessellatum").absolute()), str(tmp_path / "old.tessellatum")]


@pytest.mark.parametrize(("answer", "settled"), [(KEEP_WORKING, False), (DISCARD_CHANGES, True)])
def test_unsaved_work_is_asked_about_by_name_and_the_answer_decides(answer, settled):
    window = _Window(_Document(None, _picture(name="cat.png")), clean=False, answer=answer)
    window.current_image_bgr = object()
    assert FileController(window).settle_unsaved() is settled
    assert window.asked == ["cat.png"]


def test_saving_the_unsaved_work_settles_it_only_if_the_save_happens():
    window = _Window(_Document(None, _picture(name="cat.png")), clean=False, answer=SAVE_CHANGES)
    window.current_image_bgr = object()
    files = FileController(window)
    files.save_project = lambda: False  # the save dialog cancelled
    assert files.settle_unsaved() is False
    files.save_project = lambda: True
    assert files.settle_unsaved() is True


def test_nothing_is_asked_when_nothing_would_be_lost():
    window = _Window(_Document(None, _picture(name="cat.png")), clean=True)
    window.current_image_bgr = object()
    assert FileController(window).settle_unsaved() is True
    window = _Window(clean=False)  # no picture open
    assert FileController(window).settle_unsaved() is True
    assert window.asked == []

