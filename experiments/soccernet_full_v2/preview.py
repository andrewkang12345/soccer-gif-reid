"""Optional Tk preview for annotated frames while a video is processed."""

import cv2
from PIL import Image


class VideoPreview:
    def __init__(self, max_width=1280):
        self.max_width = max_width
        self.window = None
        self.label = None
        self.photo = None
        self.closed = False

    def open(self):
        try:
            import tkinter as tk
            from PIL import ImageTk
        except ImportError as exc:
            raise RuntimeError("Preview needs Tkinter and Pillow; omit --preview for headless use") from exc
        self.tk = tk
        self.image_tk = ImageTk
        try:
            self.window = tk.Tk()
        except tk.TclError as exc:
            raise RuntimeError("Preview needs a graphical desktop; omit --preview for headless use") from exc
        self.window.title("Soccer player preview - Q or Esc to stop")
        self.window.protocol("WM_DELETE_WINDOW", self.stop)
        self.window.bind("<q>", self.stop)
        self.window.bind("<Escape>", self.stop)
        self.label = tk.Label(self.window)
        self.label.pack()

    def stop(self, event=None):
        self.closed = True

    def show(self, frame):
        if self.closed:
            return False
        height, width = frame.shape[:2]
        if width > self.max_width:
            display = cv2.resize(frame, (self.max_width, round(height * self.max_width / width)),
                                 interpolation=cv2.INTER_AREA)
        else:
            display = frame
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        try:
            self.photo = self.image_tk.PhotoImage(Image.fromarray(rgb))
            self.label.configure(image=self.photo)
            self.window.update_idletasks()
            self.window.update()
        except self.tk.TclError:
            self.closed = True
        return not self.closed

    def close(self):
        if self.window is not None:
            try:
                self.window.destroy()
            except self.tk.TclError:
                pass
            self.window = None
            self.photo = None
