"""Small local settings form. Secrets stay in this folder's .env."""
from pathlib import Path
import re
import subprocess
import sys
import webbrowser

from dotenv import dotenv_values
import eco_config

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".env"


def save(token, owner, key, enabled, limit):
    if not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]{20,}", token):
        raise ValueError("Տեղադրիր նոր բոտի ամբողջ Telegram token-ը։")
    if owner and not re.fullmatch(r"[1-9][0-9]{0,17}", owner):
        raise ValueError("OWNER_ID-ն պետք է լինի դրական թիվ։ Այն կարող ես տեսնել /id հրամանով։")
    if key and not re.fullmatch(r"[a-zA-Z0-9_.-]+", key):
        raise ValueError("Ստուգիր ElevenLabs-ի բանալին։")
    if enabled and not (owner and (key or eco_config.load().ready)):
        raise ValueError("Լրացրու քո Telegram ID-ն և ElevenLabs-ի բանալին կամ նախ կարգավորիր ECONOMY.cmd-ը։")
    limit = limit.strip().lower()
    if not re.fullmatch(r"(?:[1-9]|10|unlimited)", limit):
        raise ValueError("Գրիր 1–10 կամ unlimited։")
    ENV.write_text(f"TELEGRAM_TOKEN={token}\nOWNER_ID={owner}\nELEVENLABS_API_KEY={key}\n"
                   f"PAID_ENABLED={int(enabled)}\nDAILY_LIMIT={limit}\n", encoding="utf-8")


def main():
    import tkinter as tk
    from tkinter import messagebox, ttk

    config = dotenv_values(ENV, interpolate=False)
    root = tk.Tk()
    root.title("DubBot  ·  Կարգավորումներ")
    root.resizable(False, False)
    frame = ttk.Frame(root, padding=22)
    frame.grid()
    ttk.Label(frame, text="DubBot   /   Telegram", font=("Segoe UI", 18, "bold")).pack(anchor="w")
    ttk.Label(frame, text="Առաջին անգամ լրացրու միայն առաջին դաշտը։", padding=(0,6)).pack(anchor="w")

    def field(name, caption, secret=False, default=""):
        ttk.Label(frame, text=caption, padding=(0,8,0,3)).pack(anchor="w")
        box = ttk.Entry(frame, width=62, show="*" if secret else "")
        box.insert(0, config.get(name) or default)
        box.pack(fill="x")
        return box

    token = field("TELEGRAM_TOKEN", "1. Telegram token   ·   Նոր բոտի բանալին @BotFather-ից", True)
    ttk.Separator(frame).pack(fill="x", pady=15)
    ttk.Label(frame, text="Միայն վճարովի փորձի համար", font=("Segoe UI", 11, "bold")).pack(anchor="w")
    owner = field("OWNER_ID", "2. Քո Telegram ID-ն   ·   Բոտին գրիր /id")
    key = field("ELEVENLABS_API_KEY", "3. ElevenLabs API key  ·  միայն Economy-ի համար պարտադիր չէ", True)
    limit = field("DAILY_LIMIT", "Քո օրական փորձերը (1–10 կամ unlimited՝ անսահման)", default="1")
    enabled = tk.BooleanVar(value=config.get("PAID_ENABLED") == "1")
    ttk.Checkbutton(frame, text="Թույլատրել մշակումը · վաճառքը միանում է առանձին",
                    variable=enabled).pack(anchor="w", pady=(14,5))
    ttk.Label(frame, text="Յուրաքանչյուր պատվերի համար պետք է հաստատում։\n"
              "Բանալիները պահվում են տեղային .env ֆայլում։ Մի՛ տարածիր այն։",
              foreground="#4d5362").pack(anchor="w", pady=(0,14))
    start = False

    def launch():
        nonlocal start
        try:
            save(token.get().strip(), owner.get().strip(), key.get().strip(), enabled.get(), limit.get().strip())
        except ValueError as error:
            messagebox.showwarning("DubBot", str(error))
            return
        except OSError:
            messagebox.showerror("DubBot", "Չհաջողվեց պահպանել .env ֆայլը։")
            return
        start = True
        root.destroy()

    bar = ttk.Frame(frame)
    bar.pack(fill="x")
    ttk.Button(bar, text="Ուղեցույց", command=lambda: webbrowser.open((ROOT/"START-HERE.html").as_uri())).pack(side="left")
    ttk.Button(bar, text="Պահել և գործարկել", command=launch).pack(side="right")
    token.focus()
    root.mainloop()
    if start:
        try:
            return subprocess.call([sys.executable, "-B", "-X", "utf8", "bot.py"], cwd=ROOT)
        except KeyboardInterrupt:
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
