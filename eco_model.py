"""Install and verify the local two-stem separator, without any account credentials."""
import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen

MODEL = Path(__file__).resolve().parent / "models" / "UVR_MDXNET_9482.onnx"
URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/" + MODEL.name
SHA256 = "9d78f8566fa8198065214ab628be1de966a500c57786695aa4b13e2b27a7727d"
SIZE = 29704738


def installed(path=MODEL):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != SIZE:
        return False
    with path.open("rb") as model:
        return hashlib.file_digest(model, "sha256").hexdigest() == SHA256


def install():
    if installed():
        return
    MODEL.parent.mkdir(exist_ok=True)
    if MODEL.parent.resolve() != MODEL.parent or MODEL.exists():
        raise ValueError("Check the existing models folder or model file.")
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as folder:
        path = Path(folder) / MODEL.name
        with urlopen(URL, timeout=100) as response, path.open("xb") as out:
            if not response.geturl().startswith("https://"):
                raise ValueError("Expected HTTPS")
            while data := response.read(256 * 1024):
                if out.tell() + len(data) > SIZE:
                    raise ValueError("Unexpected model size")
                out.write(data)
        if not installed(path):
            raise ValueError("Model verification failed")
        path.rename(MODEL)


if __name__ == "__main__":
    install()
    print("Verified", MODEL.name)
