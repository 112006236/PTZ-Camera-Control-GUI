"""Shared semantic roles for application buttons."""


def button_role_for_text(text):
    label = str(text or "").casefold()
    if any(word in label for word in ("stop", "delete", "remove", "clear", "disconnect", "cancel")):
        return "danger"
    if any(word in label for word in ("unlock", "warning")):
        return "warning"
    if any(word in label for word in ("connect", "start", "lock position")):
        return "connect"
    if any(word in label for word in ("save", "calculate", "next", "continue", "create")):
        return "primary"
    if any(word in label for word in ("open", "view", "preview", "test", "load", "info", "folder")):
        return "view"
    if any(word in label for word in ("edit", "adjust", "readjust", "recalibrate", "update")):
        return "edit"
    return "neutral"


def apply_button_role(button, role=None):
    button.setStyleSheet("")
    button.setProperty("actionRole", role or button_role_for_text(button.text()))
    button.style().unpolish(button)
    button.style().polish(button)
