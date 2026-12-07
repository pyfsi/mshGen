'''
airfoilpicker.py: airfoil choice of step 1 and of "New case": mshGen's library airfoils, the NACA presets
(NACA65A004) and "Generic NACA ...", which shows a field for any supported NACA designation
(4-digit, 5-digit or symmetric 65A-series; tools_ai/airfoils/naca.py).
'''
import panel as pn

from mshGen.tools_ai.airfoils import library as airfoils  # noqa: E402

GENERIC = "Generic NACA ..."
HELP = ("<small>4-digit (e.g. 0009, 2412), 5-digit (23012; reflexed mean line 23112) or symmetric 65A-series "
        "(65A004). Press Enter to apply.</small>")


class AirfoilPicker:
    '''Select plus a designation field. on_change(name) is called with the mshGen airfoil name (not on set()).'''

    def __init__(self, label, on_change=None, on_error=None, extra=()):
        self.on_change, self.on_error = on_change, on_error
        self._updating = False
        self.select = pn.widgets.Select(name=label, options=self._options(extra))
        self.designation = pn.widgets.TextInput(name="NACA designation", placeholder="e.g. 4412, 23012, 65A004",
                                                visible=False)
        self.help = pn.pane.HTML(HELP, visible=False, margin=(0, 10))
        self.select.param.watch(self._on_select, "value")
        self.designation.param.watch(self._on_designation, "value")
        self.widget = pn.Column(self.select, self.designation, self.help, margin=0)

    @staticmethod
    def _options(extra=()):
        options = airfoils.names_with_defaults()
        return options + [n for n in extra if n and n not in options] + [GENERIC]

    @property
    def value(self):
        return self.select.value

    @value.setter
    def value(self, name):
        self.set(name)

    @property
    def visible(self):
        return self.widget.visible

    @visible.setter
    def visible(self, flag):
        self.widget.visible = flag

    def set(self, name):
        '''Show the airfoil name (added to the options if needed, e.g. Mrev-v2_aileron or NACA4412).'''
        self._updating = True
        try:
            self.select.options = self._options([name])
            self.select.value = name
            d = airfoils.naca_designation(name)
            self._show_field(d is not None and name not in airfoils.NACA_PRESETS)
            if d:
                self.designation.value = d
        finally:
            self._updating = False

    def _show_field(self, flag):
        self.designation.visible = self.help.visible = flag

    def _on_select(self, event):
        if self._updating:
            return
        if event.new == GENERIC:
            self._show_field(True)          # the airfoil changes once a designation is entered
            if self.designation.value:
                self._on_designation(None)
            return
        self._show_field(airfoils.naca_designation(event.new) is not None
                         and event.new not in airfoils.NACA_PRESETS)
        if self.on_change:
            self.on_change(event.new)

    def _on_designation(self, event):
        if self._updating:
            return
        text = self.designation.value.strip()
        if not text:
            return
        try:
            name = airfoils.naca_name(text)
            airfoils.library_file(name)     # generate the file now: errors show here, not later
        except ValueError as e:
            if self.on_error:
                self.on_error(str(e))
            return
        self.set(name)
        self._show_field(True)
        if self.on_change:
            self.on_change(name)
