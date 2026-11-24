"""VALIDATION_SIM: held motion keys for the sim2sim terminal teleop.

A terminal only delivers characters, and X11 auto-repeat repeats only the last
pressed key, so two held keys (w + a) cannot be seen from the terminal alone.
The terminal still decides which keys start a command (focus-aware); release is
read from the X11 physical key state when a display is available.
"""

import ctypes
import ctypes.util
import os

# Motion key -> (command axis, use the upper end of the saved range).
MOTION_KEYS = {'w': (0, True), 's': (0, False), 'q': (1, True), 'e': (1, False),
               'a': (2, True), 'd': (2, False)}


class X11KeyState:
    """Physical key state from ``XQueryKeymap``; raises OSError without a usable display."""

    def __init__(self, keys):
        library = ctypes.util.find_library('X11')
        if not os.environ.get('DISPLAY') or library is None:
            raise OSError('no X11 display')
        x11 = ctypes.CDLL(library)
        x11.XOpenDisplay.argtypes, x11.XOpenDisplay.restype = [ctypes.c_char_p], ctypes.c_void_p
        x11.XStringToKeysym.argtypes, x11.XStringToKeysym.restype = [ctypes.c_char_p], ctypes.c_ulong
        x11.XKeysymToKeycode.argtypes, x11.XKeysymToKeycode.restype = [ctypes.c_void_p, ctypes.c_ulong], ctypes.c_ubyte
        x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_char * 32]
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        self._x11, self._display = x11, x11.XOpenDisplay(None)
        if not self._display:
            raise OSError('cannot open X11 display')
        self._codes = {key: x11.XKeysymToKeycode(self._display, x11.XStringToKeysym(key.encode())) for key in keys}
        if not all(self._codes.values()):
            self.close()
            raise OSError('motion key has no X11 keycode')
        self._keymap = (ctypes.c_char * 32)()

    def down(self):
        self._x11.XQueryKeymap(self._display, self._keymap)
        raw = self._keymap.raw
        return {key for key, code in self._codes.items() if raw[code >> 3] & (1 << (code & 7))}

    def close(self):
        if self._display:
            self._x11.XCloseDisplay(self._display)
            self._display = None


class HeldKeys:
    """Most recently pressed, still-held motion key per axis."""

    def __init__(self, timeout=.5):
        self.timeout = timeout
        self._order = {}
        self._count = 0

    def press(self, key):
        self._count += 1
        self._order[key] = self._count

    def clear(self):
        self._order.clear()

    def update(self, down, idle):
        """``down``: physically held keys, or None without X11 (then a terminal-input deadman clears all keys)."""
        if down is None:
            if idle > self.timeout:
                self._order.clear()
        else:
            self._order = {key: n for key, n in self._order.items() if key in down}

    def targets(self, ranges):
        """Per-axis command from ``ranges`` [(low, high)] * 3; None where no key is held."""
        out = [None, None, None]
        for key in sorted(self._order, key=self._order.get):
            axis, upper = MOTION_KEYS[key]
            out[axis] = float(ranges[axis][1 if upper else 0])
        return out
