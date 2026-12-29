"""Local provider settings, separate from Telegram and ElevenLabs configuration."""
from dataclasses import dataclass, field
from hashlib import sha256
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from dotenv import dotenv_values

FILE = Path(__file__).resolve().with_name(".env.economy")
FREE = "s3-pro-free"
PAID = "s3-pro"


@dataclass(frozen=True)
class Keys:
    gemini: str = field(default="", repr=False)
    fish: str = field(default="", repr=False)
    model: str = FREE

    @property
    def ready(self):
        return self.model in (FREE, PAID) and all(
            re.fullmatch(r"[A-Za-z0-9_.=-]{12,512}", v) for v in (self.gemini, self.fish))

    def version(self):
        return sha256(f"{self.gemini}|{self.fish}|{self.model}".encode()).hexdigest()


def load():
    values = dotenv_values(FILE, interpolate=False) if FILE.is_file() else {}
    values.update(os.environ)
    return Keys((values.get("GEMINI_API_KEY") or "").strip(), (values.get("FISH_API_KEY") or "").strip(),
                (values.get("FISH_MODEL") or FREE).strip())


def save(keys):
    if not keys.ready:
        raise ValueError("Ստուգիր երկու API բանալիները։ Դրանք գրիր առանց բացատների և չակերտների։")
    with NamedTemporaryFile("w", dir=FILE.parent, prefix=".eco-", suffix=".tmp",
                           encoding="utf-8", delete=False) as out:
        out.write(f"GEMINI_API_KEY={keys.gemini}\nFISH_API_KEY={keys.fish}\nFISH_MODEL={keys.model}\n")
    os.replace(out.name, FILE)


def main():
    import tkinter as tk
    from tkinter import messagebox, ttk
    import webbrowser
    import eco_model

    settings = load()
    root = tk.Tk()
    root.title("VoxBridge  ·  Economy")
    root.resizable(False, False)
    frame = ttk.Frame(root, padding=22)
    frame.pack()
    ttk.Label(frame, text="VoxBridge   /   Economy", font=("Segoe UI", 18, "bold")).pack(anchor="w")
    ttk.Label(frame, text="Տեղադրիր բանալիները միայն այստեղ։ Դրանք կպահվեն այս համակարգչում։").pack(anchor="w", pady=(5, 8))

    def entry(label, link, default):
        line = ttk.Frame(frame)
        line.pack(fill="x", pady=(10, 4))
        ttk.Label(line, text=label, font=("Segoe UI", 10, "bold")).pack(side="left")
        ttk.Button(line, text="Բացել կայքը ↗", command=lambda: webbrowser.open(link)).pack(side="right")
        box = ttk.Entry(frame, show="*", width=66)
        box.insert(0, default)
        box.pack(fill="x")
        return box

    google = entry("1. Gemini API key", "https://aistudio.google.com/api-keys", settings.gemini)
    fish = entry("2. Fish Audio API key  ·  TTS", "https://fish.audio/app/api-keys/", settings.fish)
    paid = tk.BooleanVar(value=settings.model == PAID)
    ttk.Checkbutton(frame, text="Օգտագործել վճարովի Fish S3 Pro՝ փորձնականի փոխարեն",
                    variable=paid).pack(anchor="w", pady=(18, 5))
    ttk.Label(frame, foreground="#415268",
              text="Առանց նշման կօգտագործվի միայն S3 Pro Free՝ փորձարկման համար։\n"
                   "Gemini-ի արժեքը կախված է քո սակագնից։ Հաստատումները Telegram-ում են։\n"
                   "Պահելը չի գործարկում վճարովի հարցում կամ բոտի երկրորդ օրինակ։").pack(anchor="w")
    if not eco_model.installed():
        ttk.Label(frame, text="Պահելուց առաջ կտեղադրվի UVR մոդելը (մոտ 30 ՄԲ)։").pack(anchor="w")

    def finish():
        keys = Keys(google.get().strip(), fish.get().strip(), PAID if paid.get() else FREE)
        if not keys.ready:
            messagebox.showwarning("Economy", "Լրացրու երկու բանալիները՝ առանց բացատների ու չակերտների։")
            return
        button.configure(state="disabled", text="Ստուգում եմ տեղային մոդելը…")
        root.update_idletasks()
        try:
            eco_model.install()
            save(keys)
        except Exception:
            messagebox.showerror("Economy", "Չհաջողվեց տեղադրել մոդելը կամ պահել տվյալները։ Ստուգիր կապն ու պանակը։")
            button.configure(state="normal", text="Պահել")
            return
        messagebox.showinfo("VoxBridge", "Պահված է։ Բոտին գրիր /economy, ապա ուղարկիր հոլովակը և ընտրիր լեզուն։")
        root.destroy()

    button = ttk.Button(frame, text="Պահել", command=finish)
    button.pack(fill="x", pady=(17, 0))
    google.focus()
    root.mainloop()


if __name__ == "__main__":
    main()
