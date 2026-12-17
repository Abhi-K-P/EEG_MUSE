from pyqtgraph.Qt import QtCore, QtGui, QtWidgets


def qt_enum(parent, enum_group: str, member: str):
    group = getattr(parent, enum_group, None)
    if group is not None and hasattr(group, member):
        return getattr(group, member)
    return getattr(parent, member)


DASH_LINE = qt_enum(QtCore.Qt, "PenStyle", "DashLine")
DOT_LINE = qt_enum(QtCore.Qt, "PenStyle", "DotLine")
NO_PEN = qt_enum(QtCore.Qt, "PenStyle", "NoPen")
ALIGN_CENTER = qt_enum(QtCore.Qt, "AlignmentFlag", "AlignCenter")
ANTIALIAS_HINT = qt_enum(QtGui.QPainter, "RenderHint", "Antialiasing")


APP_STYLESHEET = """
    QMainWindow, QWidget {
        background-color: #161b22;
        color: #dce3ec;
        font-family: 'Segoe UI', Arial, sans-serif;
    }
    QPushButton {
        background-color: #222933;
        border: 1px solid #384352;
        border-radius: 5px;
        padding: 6px 12px;
        font-weight: bold;
    }
    QPushButton:hover {
        background-color: #2f3947;
    }
    QComboBox {
        background-color: #222933;
        border: 1px solid #384352;
        border-radius: 5px;
        padding: 5px 10px;
        font-weight: bold;
    }
"""


class SessionBreakdownBar(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(20)
        self.calm_pct = 0.0
        self.neutral_pct = 100.0
        self.active_pct = 0.0

    def set_percentages(self, calm: float, neutral: float, active: float) -> None:
        self.calm_pct = calm
        self.neutral_pct = neutral
        self.active_pct = active
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(ANTIALIAS_HINT)

        width = float(self.width())
        height = float(self.height())
        total = self.calm_pct + self.neutral_pct + self.active_pct

        if total <= 0.0:
            painter.fillRect(QtCore.QRectF(0, 0, width, height), QtGui.QColor("#222933"))
            painter.end()
            return

        w_calm = width * (self.calm_pct / total)
        w_neutral = width * (self.neutral_pct / total)
        w_active = width - w_calm - w_neutral

        painter.setPen(NO_PEN)
        if w_calm > 0.0:
            painter.setBrush(QtGui.QColor("#2ea06f"))
            painter.drawRect(QtCore.QRectF(0, 0, w_calm, height))
        if w_neutral > 0.0:
            painter.setBrush(QtGui.QColor("#4aa3df"))
            painter.drawRect(QtCore.QRectF(w_calm, 0, w_neutral, height))
        if w_active > 0.0:
            painter.setBrush(QtGui.QColor("#d9922b"))
            painter.drawRect(QtCore.QRectF(w_calm + w_neutral, 0, w_active, height))
        painter.end()
