"""Select pages, convert one score locally, and open its review report."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tkinter as tk
from tkinter import filedialog, font, messagebox, ttk

from .desktop import Conversion, convert

INK = '#182f3a'
MUTED = '#506773'
PAPER = '#f1f5f6'
ACCENT = '#076b60'
LINE = '#d9e3e6'
NOTATION = {'Automatic': 'auto', 'Western': 'western', 'Byzantine': 'byzantine'}
SPEED = {'Quiet  ·  1 thread': 1, 'Balanced  ·  2 threads': 2, 'Faster  ·  4 threads': 4}


def open_path(path: Path) -> None:
    """Use the system viewer with the system library path."""
    if not path.exists():
        raise FileNotFoundError(f'Cannot find {path.name}.')
    if sys.platform == 'win32':
        os.startfile(str(path))
        return
    env = os.environ.copy()
    if getattr(sys, 'frozen', False):
        original = env.pop('LD_LIBRARY_PATH_ORIG', '')
        if original:
            env['LD_LIBRARY_PATH'] = original
        else:
            env.pop('LD_LIBRARY_PATH', None)
        env['PATH'] = os.pathsep.join(p for p in env['PATH'].split(os.pathsep) if p != str(Path(sys._MEIPASS) / 'bin'))
    subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(path)],
                     env=env, start_new_session=True)


def _theme(root):
    style = ttk.Style(root)
    style.theme_use('clam')
    font.nametofont('TkDefaultFont').configure(size=11)
    style.configure('.', background='white', foreground=INK)
    style.configure('TButton', background='white', bordercolor=LINE, padding=(10, 7), borderwidth=1)
    style.map('TButton', background=[('active', PAPER)], foreground=[('disabled', '#82949c')])
    style.configure('Go.TButton', background=ACCENT, foreground='white', bordercolor=ACCENT, padding=(18, 11))
    style.map('Go.TButton', background=[('disabled', '#d8e4e4'), ('active', '#04574e')],
              foreground=[('disabled', '#536873')])
    style.configure('TCombobox', padding=6, bordercolor=LINE, arrowcolor=INK)
    style.map('TCombobox', fieldbackground=[('readonly', 'white')])
    style.configure('TCheckbutton', padding=(0, 5))
    style.map('TCheckbutton', background=[('active', 'white')])
    style.configure('Horizontal.TProgressbar', background=ACCENT, troughcolor=LINE, thickness=4)
    style.configure('Muted.TLabel', foreground=MUTED)
    style.configure('Title.TLabel', font=('TkDefaultFont', 13, 'bold'))


class ReaderWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.sources: list[Path] = []
        self.destination: Path | None = None
        self.job: Conversion | None = None
        self.closing = False
        self.stopping = False
        self.folder: Path | None = None
        self.report: Path | None = None
        root.title('ScoreReader')
        root.configure(background=PAPER)
        _theme(root)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        header = tk.Frame(root, bg=INK, padx=24, pady=17)
        header.grid(row=0, column=0, sticky='ew')
        logo = tk.Canvas(header, width=39, height=36, bg=INK, highlightthickness=0)
        logo.pack(side='left', padx=(0, 12))
        for y in range(9, 30, 5):
            logo.create_line(0, y, 35, y, fill='#7699a2')
        logo.create_line(15, 23, 15, 7, 29, 4, 29, 19, fill='#95f1d1', width=3)
        for x, y in ((11, 24), (25, 20)):
            logo.create_oval(x - 5, y - 3, x + 5, y + 3, fill='#95f1d1', outline='')
        tk.Label(header, text='ScoreReader', fg='white', bg=INK, font=('TkDefaultFont', 18, 'bold')).pack(side='left')
        tk.Label(header, text='Offline  •  Files stay on this computer', fg='#b7e9da', bg=INK).pack(side='right')

        main = tk.Frame(root, bg=PAPER)
        main.grid(row=1, column=0, sticky='nsew', padx=20, pady=(20, 12))
        main.rowconfigure(0, weight=1)
        main.columnconfigure(0, weight=1)
        left = ttk.Frame(main, padding=20)
        left.grid(row=0, column=0, sticky='nsew')
        left.rowconfigure(2, weight=1)
        left.columnconfigure(0, weight=1)
        ttk.Label(left, text='Score pages', style='Title.TLabel').grid(row=0, column=0, sticky='w')
        self.add = ttk.Button(left, text='Add files…', command=self.choose)
        self.add.grid(row=0, column=1, sticky='e')
        ttk.Label(left, text='Arrange PDF files or images in reading order.', style='Muted.TLabel').grid(
            row=1, column=0, columnspan=2, sticky='w', pady=(7, 13))
        box = tk.Frame(left, bg='white', highlightthickness=1, highlightbackground=LINE)
        box.grid(row=2, column=0, columnspan=2, sticky='nsew')
        self.pages = tk.Listbox(box, width=48, height=8, fg=INK, bg='white', activestyle='none',
                                relief='flat', highlightthickness=0, selectbackground='#d3efe9',
                                selectforeground=INK, exportselection=False)
        ybar = ttk.Scrollbar(box, command=self.pages.yview)
        xbar = ttk.Scrollbar(box, command=self.pages.xview, orient='horizontal')
        self.pages.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        ybar.pack(side='right', fill='y')
        xbar.pack(side='bottom', fill='x')
        self.pages.pack(expand=True, fill='both', padx=6, pady=6)
        self.empty = tk.Button(box, text='Choose a PDF or page images…', fg=ACCENT, bg='white',
                               relief='flat', activebackground=PAPER, activeforeground=ACCENT,
                               borderwidth=0, command=self.choose, takefocus=False)
        self.empty.place(relx=0.5, rely=0.44, anchor='center')
        self.pages.bind('<<ListboxSelect>>', lambda _: self.controls())
        self.pages.bind('<Delete>', lambda _: self.edit(0))
        row = ttk.Frame(left)
        row.grid(row=3, column=0, columnspan=2, sticky='ew', pady=(10, 0))
        self.up = ttk.Button(row, text='Move up', command=lambda: self.edit(-1))
        self.down = ttk.Button(row, text='Move down', command=lambda: self.edit(1))
        self.remove = ttk.Button(row, text='Remove', command=lambda: self.edit(0))
        self.up.pack(side='left')
        self.down.pack(side='left', padx=6)
        self.remove.pack(side='right')

        settings = ttk.Frame(main, padding=20)
        settings.grid(row=0, column=1, sticky='ns', padx=(12, 0))
        ttk.Label(settings, text='Recognition', style='Title.TLabel').pack(anchor='w')
        self.notation = self.menu(settings, 'Notation', NOTATION, 0)
        self.speed = self.menu(settings, 'CPU use', SPEED, 1)
        self.ocr = tk.BooleanVar(value=True)
        self.split = tk.BooleanVar(value=False)
        self.text = ttk.Checkbutton(settings, text='Read scanned lyrics', variable=self.ocr)
        self.text.pack(anchor='w', pady=(14, 0))
        self.voices = ttk.Checkbutton(settings, text='Separate choir voices', variable=self.split)
        self.voices.pack(anchor='w')

        exports = ttk.Frame(root, padding=(20, 14))
        exports.grid(row=2, column=0, padx=20, pady=(0, 12), sticky='ew')
        exports.columnconfigure(0, weight=1)
        ttk.Label(exports, text='MusicXML, ABC and offline review').grid(row=0, column=0, sticky='w')
        self.location = tk.StringVar(value='A new folder beside the first file')
        ttk.Label(exports, textvariable=self.location, style='Muted.TLabel', wraplength=530).grid(
            row=1, column=0, sticky='w', pady=(4, 0))
        self.change = ttk.Button(exports, text='Change folder…', command=self.choose_folder)
        self.change.grid(row=0, column=1, rowspan=2)
        bottom = ttk.Frame(root, padding=(20, 16))
        bottom.grid(row=3, column=0, sticky='ew')
        bottom.columnconfigure(0, weight=1)
        self.status = tk.StringVar(value='Add the pages of one score to start.')
        ttk.Label(bottom, textvariable=self.status, wraplength=348).grid(row=0, column=0, sticky='w')
        self.progress = ttk.Progressbar(bottom)
        self.progress.grid(row=1, column=0, sticky='ew', padx=(0, 16), pady=(8, 0))
        self.open_folder = ttk.Button(bottom, text='Show files', command=lambda: self.open(self.folder))
        self.review = ttk.Button(bottom, text='Open review', command=lambda: self.open(self.report))
        self.go = ttk.Button(bottom, text='Read score', command=self.run, style='Go.TButton')
        for i, button in enumerate((self.open_folder, self.review, self.go), 1):
            button.grid(row=0, column=i, rowspan=2, padx=(6, 0))
        root.bind('<Control-o>', lambda _: self.choose())
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.controls()
        self.add.focus_set()
        root.update_idletasks()
        root.minsize(min(root.winfo_reqwidth(), root.winfo_screenwidth()),
                     min(root.winfo_reqheight(), root.winfo_screenheight()))

    @staticmethod
    def menu(parent, label, values, index):
        ttk.Label(parent, text=label, style='Muted.TLabel').pack(anchor='w', pady=(16, 4))
        menu = ttk.Combobox(parent, values=list(values), state='readonly', width=24)
        menu.current(index)
        menu.pack(fill='x')
        return menu

    def controls(self):
        selection = self.pages.curselection()
        i = selection[0] if selection else -1
        busy = self.job is not None
        for widget in (self.add, self.change, self.text, self.voices, self.notation, self.speed):
            widget.state(['disabled' if busy else '!disabled'])
        for button, enabled in ((self.up, i > 0), (self.down, 0 <= i < len(self.sources) - 1),
                                (self.remove, i >= 0), (self.open_folder, self.folder),
                                (self.review, self.report)):
            button.state(['!disabled' if enabled and not busy else 'disabled'])
        self.go.configure(text='Cancel' if busy else 'Read score')
        self.go.state(['!disabled' if self.sources and not self.stopping else 'disabled'])

    def refresh(self, selected):
        self.pages.delete(0, tk.END)
        for i, source in enumerate(self.sources, 1):
            self.pages.insert(tk.END, f'{i:>2}    {source.name}')
        if self.sources:
            self.empty.place_forget()
            self.pages.selection_set(selected)
            self.pages.see(selected)
            self.status.set('Ready to read one score.')
        else:
            self.empty.place(relx=0.5, rely=0.44, anchor='center')
            self.status.set('Add the pages of one score to start.')
        self.folder = self.report = None
        self.location.set(str(self.destination) if self.destination else 'A new folder beside the first file')
        self.controls()

    def choose(self):
        if self.job:
            return
        paths = filedialog.askopenfilenames(title='Add score pages', filetypes=[
            ('Scores', '*.pdf *.png *.jpg *.jpeg *.tif *.tiff *.PDF *.PNG *.JPG *.JPEG *.TIF *.TIFF'),
            ('All files', '*')])
        if paths:
            self.sources.extend(Path(p) for p in paths)
            self.refresh(len(self.sources) - 1)

    def edit(self, change):
        selected = self.pages.curselection()
        if not selected or self.job:
            return
        i = selected[0]
        if change and 0 <= i + change < len(self.sources):
            self.sources.insert(i + change, self.sources.pop(i))
            self.refresh(i + change)
        elif change == 0:
            self.sources.pop(i)
            self.refresh(min(i, len(self.sources) - 1))

    def choose_folder(self):
        chosen = filedialog.askdirectory(title='Save the new score folder here')
        if chosen:
            self.destination = Path(chosen)
            self.location.set(str(self.destination))
            self.folder = self.report = None
            self.controls()

    def run(self):
        if self.job:
            self.stop()
            return
        try:
            self.job = convert(self.sources, self.destination or self.sources[0].parent,
                               notation=NOTATION[self.notation.get()], threads=SPEED[self.speed.get()],
                               ocr=self.ocr.get(), split=self.split.get())
        except (OSError, ValueError) as exc:
            messagebox.showerror('Cannot start the reader', str(exc))
            return
        self.report = self.folder = None
        self.started = time.monotonic()
        self.progress.configure(mode='indeterminate')
        self.progress.start()
        self.controls()
        self.poll()

    def stop(self):
        if self.job and not self.stopping:
            self.stopping = True
            self.job.cancel()
            self.controls()
            self.root.after(4000, self.force_stop, self.job)

    def force_stop(self, job):
        if self.job is job:
            job.cancel(force=True)

    def close(self):
        if self.job:
            self.closing = True
            self.stop()
        else:
            self.root.destroy()

    def poll(self):
        job = self.job
        code = job.process.poll()
        if code is None:
            elapsed = int(time.monotonic() - self.started)
            self.status.set('Stopping…' if self.stopping else f'Reading the score  ·  {elapsed} s')
            self.root.after(400, self.poll)
            return
        self.job = None
        self.progress.stop()
        self.progress.configure(mode='determinate', value=0)
        self.folder = job.folder
        self.location.set(str(job.folder))
        try:
            if self.closing:
                self.root.destroy()
                return
            if self.stopping:
                self.status.set('Canceled. The folder can contain partial files.')
            elif code:
                self.status.set('The reader could not complete the score.')
                messagebox.showerror('Cannot read the score', job.last_message())
            else:
                data = json.loads((job.folder / (job.name + '.hymn.json')).read_bytes())
                review = job.folder / (job.name + '.review.html')
                self.report = review if review.is_file() else None
                pages = sum(bool(p.get('read')) for p in data['pages'])
                total = len(data['pages'])
                unit = 'page' if total == 1 else 'pages'
                count = str(total) if pages == total else f'{pages} of {total}'
                self.status.set(f"Read {count} {unit}  ·  {data['notes']} notes")
        except (OSError, ValueError, KeyError) as exc:
            self.status.set('Check the output files.')
            messagebox.showerror('Cannot read the summary', str(exc))
        finally:
            job.close()
            self.stopping = False
        self.controls()

    @staticmethod
    def open(path):
        try:
            open_path(path)
        except OSError as exc:
            messagebox.showerror('Cannot open the file or folder', str(exc))


def show() -> int:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f'ScoreReader could not open a desktop window. {exc}', file=sys.stderr)
        return 1
    ReaderWindow(root)
    root.mainloop()
    return 0
