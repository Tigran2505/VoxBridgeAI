"""Make one small local MP4 for Telegram without starting the bot or using API keys."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from media import MAX_BYTES, MAX_SECONDS, MediaError, extract, ffmpeg

FORMATS = {".mp4": "mov", ".mov": "mov", ".m4v": "mov", ".mkv": "matroska", ".webm": "matroska"}


def parse_start(value):
    if not re.fullmatch(r"(?:[0-9]{1,3}:)?[0-5]?[0-9]:[0-5][0-9]|[0-9]{1,6}", value):
        raise MediaError("Սկիզբը գրիր վայրկյաններով կամ ժամ, րոպե ու վայրկյան ձևով՝ 00:12:30։")
    total = 0
    for part in value.split(":"):
        total = total * 60 + int(part)
    return total


def make_clip(src: Path, out: Path, start: int, seconds: int):
    fmt = FORMATS.get(src.suffix.lower())
    if not fmt or not src.is_file():
        raise MediaError("Ընտրիր MP4, MOV, M4V, MKV կամ WebM տեսանյութ։")
    if out.suffix.lower() != ".mp4" or out.exists():
        raise MediaError("Պահելու համար ընտրիր նոր անուն՝ .mp4 վերջավորությամբ։")
    if start < 0 or not 1 <= seconds <= MAX_SECONDS:
        raise MediaError("Ընտրիր 1–120 վրկ տևողություն։")
    bitrate = min(2_000_000, int(0.92 * MAX_BYTES * 8 / seconds) - 128_000)
    fit = ("scale=w='min(iw,if(gt(iw,ih),1280,720))':h='min(ih,if(gt(iw,ih),720,1280))'"
           ":force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1,fps=25")
    with TemporaryDirectory(prefix="vox-cut-") as tmp:
        stage = Path(tmp) / "clip.mp4"
        ffmpeg("-protocol_whitelist", "file", "-ss", start, "-f", fmt, "-i", src.resolve(),
               "-map", "0:V:0", "-map", "0:a:0", "-map_metadata", "-1", "-map_chapters", "-1",
               "-t", seconds, "-vf", fit, "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-preset", "veryfast", "-crf", "21", "-maxrate", bitrate, "-bufsize", bitrate,
               "-c:a", "aac", "-ar", "48000", "-ac", 2, "-b:a", "128k",
               "-movflags", "+faststart", "-fs", MAX_BYTES + 1, stage)
        _, actual = extract(stage)
        if abs(actual - seconds) > 0.2:
            raise MediaError("Նշված հատվածը չի տեղավորվում ֆայլում։ Ընտրիր ավելի վաղ սկիզբ կամ կարճ տևողություն։")
        with out.open("xb") as target:
            target.write(stage.read_bytes())
    return actual


def main():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("VoxBridge · MP4")
    root.resizable(False, False)
    frame = ttk.Frame(root, padding=22)
    frame.pack()
    ttk.Label(frame, text="Ընտրիր հատվածը", font=("Segoe UI", 17, "bold")).pack(anchor="w")
    ttk.Label(frame, text="Սկզբնական ֆայլը չի փոխվի։ Ոչինչ չի ուղարկվի ինտերնետով։").pack(anchor="w", pady=(4, 16))
    source = tk.StringVar()

    def browse():
        path = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.mkv *.mov *.m4v *.webm")])
        if path:
            source.set(path)

    ttk.Button(frame, text="Ընտրել տեսանյութը…", command=browse).pack(anchor="w")
    ttk.Label(frame, textvariable=source, wraplength=440).pack(anchor="w", pady=6)
    ttk.Label(frame, text="Սկիզբը  ·  օրինակ՝ 00:12:30 կամ 750 վայրկյան").pack(anchor="w")
    start = ttk.Entry(frame)
    start.insert(0, "00:00:00")
    start.pack(fill="x", pady=(3, 10))
    ttk.Label(frame, text="Տևողությունը վայրկյաններով  ·  1–120").pack(anchor="w")
    length = ttk.Entry(frame)
    length.insert(0, "15")
    length.pack(fill="x", pady=(3, 12))
    status = tk.StringVar()
    pool = ThreadPoolExecutor(max_workers=1)

    def finish(job, out):
        if not job.done():
            root.after(200, finish, job, out)
            return
        save.configure(state="normal")
        status.set("")
        try:
            actual = job.result()
        except (MediaError, OSError) as err:
            messagebox.showerror("VoxBridge", str(err))
            return
        messagebox.showinfo("VoxBridge", f"Պատրաստ է · {actual:.1f} վրկ · {out.stat().st_size/1e6:.1f} ՄԲ\n"
                            f"{out}\n\nTelegram-ում սեղմիր 📎 ու ուղարկիր այս MP4-ը բոտին։")

    def export():
        if not source.get():
            browse()
        if not source.get():
            return
        try:
            offset = parse_start(start.get().strip())
            duration = int(length.get().strip())
            if not 1 <= duration <= MAX_SECONDS:
                raise ValueError
        except (MediaError, ValueError):
            messagebox.showerror("VoxBridge", "Սկիզբը գրիր օրինակ 00:12:30, իսկ տևողությունը՝ 1–120 ամբողջ վայրկյան։")
            return
        src = Path(source.get())
        path = filedialog.asksaveasfilename(initialdir=src.parent, defaultextension=".mp4",
                initialfile=f"VoxBridge-{offset}-{duration}.mp4", filetypes=[("MP4", "*.mp4")])
        if path:
            save.configure(state="disabled")
            status.set("Պատրաստում եմ MP4-ը…")
            job = pool.submit(make_clip, src, Path(path), offset, duration)
            root.after(200, finish, job, Path(path))

    save = ttk.Button(frame, text="Պահել նոր MP4…", command=export)
    save.pack(fill="x")
    ttk.Label(frame, textvariable=status).pack(anchor="w", pady=(6, 0))
    root.protocol("WM_DELETE_WINDOW", lambda: None if save.instate(["disabled"]) else root.destroy())
    root.mainloop()
    pool.shutdown()


if __name__ == "__main__":
    main()
